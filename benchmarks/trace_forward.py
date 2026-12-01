"""A trace of a small forward: the first `--layers` layers of a Bamba checkpoint on streamed shards, to see how the latency of
bringing a layer's weights compares with the time of computing with them.

    python benchmarks/trace_forward.py --dir /data/bamba --devices cuda:0 cuda:1 cuda:2 cuda:3 --layers 4 --out results/trace4

For each transfer backend (and layout, delivery "event") it measures, on one worker, with a block of `--block` tokens:

  serial     every layer on its own, with the device synchronized between the steps, so that each number is one thing:
               transfer   from the request for the layer's unit until its bytes are complete on the worker's GPU (control round trip,
                          the owner's submission, the copies from all owners). `copy` is the part the owner measured: submission
                          to completion of the copies
               compute    the layer's arithmetic with the weights already there
             median over `--repeats` passes. This is the answer to "how long does communication take against computation"
  pipelined  the normal path: nothing waits on the host, the next layer's transfer is requested while the current layer computes.
             Wall time of the `--layers` layers, median over the passes. If transfers hid completely behind computation it would
             equal the resident time; if nothing overlapped it would equal the serial sum
  resident   the same layers on a resident copy (no transfers): the computation alone

and it saves one pipelined pass as a Chrome / Perfetto trace (`trace_<backend>.json`: the owner's transfers per slot, the worker's
requests and its device work per layer). Open it at https://ui.perfetto.dev or chrome://tracing.

Notes on reading it. A layer's computation in the trace starts when the previous layer's ended and its own request returned, and
ends when its completion event was observed (polled every 50 microseconds): it includes any time the device waited for the
layer's weights. Layers of this model differ (attention or Mamba) and so do their sizes. The numbers are for one machine and one
block size; with a longer block the computation grows and the transfer does not.
`--smoke`: a small random Bamba with every owner on the first device, to try the script on one GPU (its numbers mean nothing).
"""
import argparse
import json
import os
import statistics
import time

os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")
import torch
import torch.nn.functional as F

from paramplane import Client, Placement, Service, build_manifest
from paramplane.adapters import bamba_stepping
from paramplane.adapters.bamba import f32
from paramplane.diagnostics import provenance
from paramplane.manifest import checkpoint_source
from paramplane.service import trace as owner_trace


def layer(st, i, w, h, pos):
    """One layer of the adapter's stepping forward (the body of Stepper._block), on weights `w`."""
    m = st.m
    p = f"model.layers.{i}."
    u = m.rms(h, w[p + "input_layernorm.weight"].float(), m.eps)
    h = h + (st._mamba(i, w, p + "mamba.", u) if m.kinds[i] == "mamba" else st._attn(i, w, p + "self_attn.", u, pos))
    u = m.rms(h, w[p + "pre_ff_layernorm.weight"].float(), m.eps)
    ff = p + "feed_forward."
    return h + F.linear(F.silu(F.linear(u, f32(w[ff + "gate_proj.weight"]))) * F.linear(u, f32(w[ff + "up_proj.weight"])), f32(w[ff + "down_proj.weight"]))


class mark:
    """An NVTX range (visible to Nsight Systems) around a phase of the measurement; nothing when profiling markers are off."""
    on = False

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        if mark.on:
            torch.cuda.nvtx.range_push(self.name)

    def __exit__(self, *exc):
        if mark.on:
            torch.cuda.nvtx.range_pop()


def measure(endpoint, dev, adapter, ids, L, repeats, traced):
    """-> serial per-layer medians (streaming only), pipelined wall times, and the client's trace of one pipelined pass."""
    out = {}
    with Client.connect(endpoint, device=dev) as c:
        model = c.wrap(adapter, execution="fp32_reference", prefetch_depth=1)
        sync = lambda: torch.cuda.synchronize(dev)
        units = [f"layer.{i}" for i in range(L)]

        def setup():
            st = model.stepper(block=len(ids))
            h = st.outer.embed(ids).float()
            pos = torch.arange(0, len(ids), device=model.device)
            sync()
            return st, h, pos

        with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
            for _ in range(2):                                       # warm-up: kernel compilation, the owners' first transfers
                st, h, pos = setup()
                for i, u in enumerate(units):
                    with c.use(u) as w:
                        h = layer(st, i, w, h, pos)
                sync()
            if c.streaming:                                          # serial: one thing at a time
                tr, cp = [[] for _ in units], [[] for _ in units]
                for rep_i in range(repeats):
                    st, h, pos = setup()
                    for i, u in enumerate(units):
                        t0 = time.perf_counter()
                        with c.use(u) as w:
                            with mark(f"serial transfer {i}"):
                                sync()                               # the unit's bytes are complete on this device
                            t1 = time.perf_counter()
                            with mark(f"serial compute {i}"):
                                h = layer(st, i, w, h, pos)
                                sync()
                            t2 = time.perf_counter()
                        tr[i].append(t1 - t0)
                        cp[i].append(t2 - t1)
                out["serial"] = {"transfer_seconds": [statistics.median(x) for x in tr], "compute_seconds": [statistics.median(x) for x in cp],
                                 "transfer_min_max": [[min(x), max(x)] for x in tr], "compute_min_max": [[min(x), max(x)] for x in cp]}
            walls = []
            for _ in range(repeats):                                 # pipelined: the normal path
                st, h, pos = setup()
                t0 = time.perf_counter()
                with mark("pipelined pass" if c.streaming else "resident pass"):
                    for i, u in enumerate(units):
                        with c.use(u, hint=units[i + 1] if i + 1 < L else None) as w:
                            h = layer(st, i, w, h, pos)
                    sync()
                walls.append(time.perf_counter() - t0)
            out["pipelined_seconds"] = statistics.median(walls)
            out["pipelined_min_max"] = [min(walls), max(walls)]
            out["device_syncs_by_the_package"] = c.stats["device_syncs"]
            out["fingerprint"] = float(h.float().abs().mean())
    if traced:                                                       # one more pipelined pass with the client's tracer on
        owner_trace(endpoint)
        with Client.connect(endpoint, device=dev, trace=True) as c:
            model = c.wrap(adapter, execution="fp32_reference", prefetch_depth=1)
            with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
                for rep in range(2):
                    st = model.stepper(block=len(ids))
                    h = st.outer.embed(ids).float()
                    pos = torch.arange(0, len(ids), device=model.device)
                    torch.cuda.synchronize(dev)
                    time.sleep(0.05)
                    if rep == 1:
                        owner_trace(endpoint)
                        c.trace_events()
                        t_begin = time.time()
                    for i in range(L):
                        with c.use(f"layer.{i}", hint=f"layer.{i + 1}" if i + 1 < L else None) as w:
                            h = layer(st, i, w, h, pos)
                    torch.cuda.synchronize(dev)
                    t_end = time.time()
                time.sleep(0.2)
                out["trace"] = {"begin": t_begin, "end": t_end, "worker": c.trace_events(), "owners": owner_trace(endpoint)}
    return out


def chrome(path, tr, L):
    t0 = tr["begin"]
    us = lambda t: (t - t0) * 1e6
    ev, rows = [], []
    for e in tr["owners"]:
        if e["kind"] == "transfer" and e["owner"] == 0:
            ev.append({"name": "transfer " + e["unit"], "cat": "transfer", "ph": "X", "pid": "owner 0 (the worker's GPU)", "tid": f"slot {e['slot']}", "ts": us(e["start"]), "dur": us(e["end"]) - us(e["start"])})
    prev = t0
    comp = [e for e in tr["worker"] if e["kind"] == "compute"]
    acq = [e for e in tr["worker"] if e["kind"] == "acquire"]
    for e in acq:
        ev.append({"name": "request " + ",".join(e["units"]), "cat": "request", "ph": "X", "pid": "worker", "tid": "host: request for the unit", "ts": us(e["start"]), "dur": us(e["end"]) - us(e["start"])})
    for e in comp:
        a = max(prev, e["acquired"])
        ev.append({"name": "compute " + ",".join(e["units"]), "cat": "compute", "ph": "X", "pid": "worker", "tid": "device: the layer (includes waiting for its weights)", "ts": us(a), "dur": us(e["end"]) - us(a)})
        xf = next((x for x in tr["owners"] if x["kind"] == "transfer" and x["owner"] == 0 and x["unit"] == e["units"][0]), None)
        rows.append({"unit": e["units"][0], "transfer_start_ms": 1e3 * (xf["start"] - t0) if xf else None, "transfer_end_ms": 1e3 * (xf["end"] - t0) if xf else None,
                     "device_start_ms": 1e3 * (a - t0), "device_end_ms": 1e3 * (e["end"] - t0)})
        prev = e["end"]
    json.dump({"traceEvents": ev, "displayTimeUnit": "ms"}, open(path, "w"))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1", "cuda:2", "cuda:3"])
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--block", type=int, default=64, help="tokens per forward")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--backends", nargs="+", default=["peer"])
    ap.add_argument("--layouts", nargs="+", default=["param"])
    ap.add_argument("--out", required=True, help="directory for summary.json and the trace files")
    ap.add_argument("--endpoint", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--nvtx", action="store_true", help="emit NVTX ranges around the phases (for a run under Nsight Systems; keep such runs apart from timing runs)")
    ap.add_argument("--no-trace", action="store_true", help="skip the traced pass (its polling thread would show up in a profile)")
    a = ap.parse_args()
    mark.on = a.nvtx
    from transformers import AutoConfig
    os.makedirs(a.out, exist_ok=True)
    cfg = AutoConfig.from_pretrained(a.dir)
    adapter = bamba_stepping(cfg)
    ids = torch.randint(0, cfg.vocab_size, (a.block,), generator=torch.Generator().manual_seed(1)).tolist()
    manifest = build_manifest(checkpoint_source(a.dir), units=adapter.units)
    L, dev = a.layers, a.devices[0]
    endpoint = a.endpoint or os.path.join(a.dir, "ep")
    kinds = ["attention" if i in set(cfg.attn_layer_indices or []) else "mamba" for i in range(L)]
    unit_bytes = [manifest.unit_bytes(f"layer.{i}") for i in range(L)]
    summary = {"provenance": provenance(), "checkpoint": manifest.identity, "layers": L, "layer_kinds": kinds, "block_tokens": a.block, "repeats": a.repeats, "slots": a.slots,
               "owners": len(a.devices), "unit_bytes": unit_bytes, "smoke": a.smoke, "configurations": []}
    with Service.from_checkpoint(a.dir, Placement.shared_resident(dev), manifest=manifest).start(endpoint):
        res = measure(endpoint, dev, adapter, ids, L, a.repeats, False)
    summary["resident_fingerprint"] = res["fingerprint"]
    summary["resident_seconds"] = res["pipelined_seconds"]
    summary["resident_min_max"] = res["pipelined_min_max"]
    print(f"resident: {L} layers in {1e3 * res['pipelined_seconds']:.3f} ms (block of {a.block} tokens)", flush=True)
    for backend in a.backends:
        for layout in a.layouts:
            devs = a.devices if not a.smoke else [dev] * 2
            pl = Placement.sharded_stream(devs, backend=backend, slots=a.slots, layout=layout, delivery="event", allow_shared_device=a.smoke, **({"min_shard_bytes": 4096} if a.smoke else {}))
            with Service.from_checkpoint(a.dir, pl, manifest=manifest, options={"trace": True}).start(endpoint) as svc:
                res = measure(endpoint, dev, adapter, ids, L, a.repeats, not a.no_trace)
                lay = pl.build_layout(manifest)
                copies = [len(lay.unit_copies(f"layer.{i}")) + (1 if lay.staging(f"layer.{i}") else 0) for i in range(L)]     # device operations: transfers, and the copy-out
            name = f"{backend}_{layout}"
            rows = chrome(os.path.join(a.out, f"trace_{name}.json"), res.pop("trace"), L) if "trace" in res else []
            ser = res["serial"]
            cfgd = {"transport": backend, "layout": layout, "delivery": "event", "copies_per_unit": copies, **res, "traced_pass": rows,
                    "serial_sum_seconds": sum(ser["transfer_seconds"]) + sum(ser["compute_seconds"]),
                    "transfer_over_compute": [t / c for t, c in zip(ser["transfer_seconds"], ser["compute_seconds"])],
                    "transfer_over_compute_total": sum(ser["transfer_seconds"]) / sum(ser["compute_seconds"]),
                    "same_result_as_resident": abs(res["fingerprint"] - summary.get("resident_fingerprint", res["fingerprint"])) < 1e-6}
            summary["configurations"].append(cfgd)
            print(f"\n{backend}, {layout} layout, {len(devs)} owners, event delivery", flush=True)
            print(f"  {'layer':8s} {'kind':9s} {'MiB':>6s} {'ops':>6s} {'transfer ms':>12s} {'compute ms':>11s} {'transfer / compute':>19s}")
            for i in range(L):
                print(f"  {i:<8d} {kinds[i]:9s} {unit_bytes[i] / 2 ** 20:6.0f} {copies[i]:6d} {1e3 * ser['transfer_seconds'][i]:12.3f} {1e3 * ser['compute_seconds'][i]:11.3f} {cfgd['transfer_over_compute'][i]:19.2f}")
            print(f"  {'total':8s} {'':9s} {sum(unit_bytes[:L]) / 2 ** 20:6.0f} {sum(copies):6d} {1e3 * sum(ser['transfer_seconds']):12.3f} {1e3 * sum(ser['compute_seconds']):11.3f} {cfgd['transfer_over_compute_total']:19.2f}")
            print(f"  serial sum {1e3 * cfgd['serial_sum_seconds']:.3f} ms | pipelined {1e3 * res['pipelined_seconds']:.3f} ms | resident {1e3 * summary['resident_seconds']:.3f} ms "
                  f"| device-wide synchronizations by the package: {res['device_syncs_by_the_package']}", flush=True)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
