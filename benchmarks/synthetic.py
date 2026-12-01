"""Synthetic checkpoint benchmark: storage, transfer and lease costs at real sizes, without a model's arithmetic in the way.

    python benchmarks/synthetic.py --dir /tmp/pp-synth --layers 32 --dim 16384 --devices cuda:0 cuda:1 [cuda:2 ...]

Writes `layers` fp16 matrices of dim x dim to safetensors files (once). Then, for each placement, serves them and runs worker
processes that walk the units doing one matrix product per unit. The comparisons DESIGN.md §17.6 asks for are separate runs with
everything else held fixed:

  private copies vs shared resident     W workers on one GPU, each with its own copy / all mapping one copy
  replicated vs sharded                 one worker per owner device
  flat vs param layout                  same delivery, same workload
  sync vs event delivery, depth 0 vs 1  same layout, same workload
  aligned vs staggered workers          W workers per owner: same order and rate / shifted orders and every second worker at half rate
  idle source owners                    workers on the first device only; the other owners only supply their shards
  peer vs NVSHMEM transfer backend      (--backends peer nvshmem) same layout, delivery, slots and schedules

Every timed configuration is repeated (`--repeats` passes inside the same processes) and reported with its spread. Reported per run:
completed units per second (all workers), seconds per unit, the owners' parameter-wait latency (p50 / p99 / max) and transfer
times, bytes by source, coalesced requests, prefetch use, physical GPU memory (nvidia-smi: every process and context), the owners'
allocator state before and after (no growth), device-wide synchronizations on the request path, and per-worker progress.
Exactness is separate from speed: every materialized tensor is checked against the manifest's checksum before the timed part.

`--shared-device` puts every owner on the first device (a single-GPU smoke test of this script; its timings mean nothing).
Numbers are for this machine and this access pattern only.
"""
import argparse
import json
import multiprocessing as mp
import os
import statistics
import subprocess
import time

import torch

import accept
from paramplane import Client, Placement, Service, build_manifest, private_reference, status
from paramplane.adapters import prefix_units
from paramplane.diagnostics import percentiles, provenance
from paramplane.manifest import checkpoint_source
from paramplane.service import trace as owner_trace

VARIANTS = [("param", "event"), ("flat", "event"), ("param", "sync"), ("flat", "sync")]


def write_checkpoint(path, layers, dim):
    from safetensors.torch import save_file
    os.makedirs(path, exist_ok=True)
    if len([f for f in os.listdir(path) if f.endswith(".safetensors")]) == layers:
        return
    g = torch.Generator().manual_seed(0)
    for i in range(layers):
        save_file({f"layers.{i}.weight": (torch.randn(dim, dim, generator=g) / dim ** 0.5).half(), f"layers.{i}.bias": torch.randn(dim, generator=g)},
                  os.path.join(path, f"layer{i:03d}.safetensors"))


def gpu_memory():
    """Physical memory in use per GPU, by UUID (every process and context), or None without nvidia-smi."""
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"], timeout=30).decode()
        return {line.split(",")[0].strip(): int(line.split(",")[1]) * 2 ** 20 for line in out.strip().splitlines()}
    except Exception:
        return None


def walk(endpoint, device, dim, w, start, hold, out):
    """One worker process. w: index, offset (first unit), work (matrix products per unit), depth, repeats, verify, private (checkpoint
    dir or None), trace."""
    try:
        if w["private"]:
            weights, manifest = private_reference(w["private"], device=device, manifest=w["manifest"])
            dev = torch.device(device)
            units = list(manifest.units)
            c = None
        else:
            c = Client.connect(endpoint, device=device, worker=f"w{w['index']}@{device}", trace=w["trace"])
            dev = c.backend.torch_device(c.device)
            units = list(c.manifest.units)
        order = units[w["offset"]:] + units[:w["offset"]]

        class Private:                                               # the same interface over a private copy
            def use(self, u, hint=None):
                import contextlib
                return contextlib.nullcontext({n: weights[n] for n in manifest.units[u]})
        src = c if c is not None else Private()
        bad = 0
        if w["verify"] and c is not None and c.streaming:            # exactness first, outside the timed part
            for u in units:
                with c.use(u) as t:
                    bad += len(c.verify_unit(t))
        x0 = torch.randn(64, dim, device=dev, dtype=torch.float16, generator=torch.Generator(device=dev).manual_seed(1))
        (x0 @ torch.randn(dim, dim, device=dev, dtype=torch.float16)).sum().item()    # the first product on a device pays for library start-up: not timed
        x = x0
        for i, u in enumerate(order):                                # one untimed pass: allocator and stream warm-up in the worker and its owner
            with src.use(u, hint=order[(i + 1) % len(order)] if w["depth"] else None) as t:
                x = torch.tanh(x @ t[u + ".weight"].T + t[u + ".bias"].half())
        x.sum().item()
        torch.cuda.synchronize(dev)
        if c is not None:
            c.stats.update(acquires=0, acquire_seconds=0.0, device_syncs=0, ready_pending=0, prefetch_sent=0, prefetch_dropped=0)
            c.acquire_times.clear()
        out.put(("ready", w["index"], device, None))
        start.wait()
        passes, finger = [], None
        for _ in range(w["repeats"]):
            x = x0
            t0 = time.time()
            for i, u in enumerate(order):
                with src.use(u, hint=order[(i + 1) % len(order)] if w["depth"] else None) as t:
                    for _k in range(w["work"]):
                        x = torch.tanh(x @ t[u + ".weight"].T + t[u + ".bias"].half())
            finger = float(x.float().abs().mean())                   # the pass's result is read here: the only host wait of an event-delivery pass
            passes.append(time.time() - t0)
        res = {"passes": passes, "units": len(order), "bad_tensors": bad, "fingerprint": finger, "offset": w["offset"], "work": w["work"],
               "peak_worker_bytes": torch.cuda.max_memory_allocated(dev)}
        if c is not None:
            res.update(acquire=percentiles(c.acquire_times), device_syncs=c.stats["device_syncs"], ready_pending=c.stats["ready_pending"],
                       prefetch_sent=c.stats["prefetch_sent"], prefetch_dropped=c.stats["prefetch_dropped"])
            if w["trace"]:
                time.sleep(0.2)
                res["trace"] = c.trace_events()
        out.put(("done", w["index"], device, res))
        hold.wait(timeout=120)                                       # stay attached until the parent has sampled the devices' memory
        if c is not None:
            c.close()
    except BaseException as e:                                       # reported: a worker that fails ends the run
        out.put(("error", w.get("index"), device, repr(e)))
        raise


def run_workers(endpoint, dim, plan, timeout, on_start=None):
    """plan: [(device, worker config)]. on_start: called when every worker is attached and warm, just before they are released
    (the owners' measurement window starts there). -> ({(device, index): result}, wall seconds of the timed part, physical memory by GPU)."""
    ctx = mp.get_context("spawn")
    q, start, hold = ctx.Queue(), ctx.Event(), ctx.Event()
    procs = [ctx.Process(target=walk, args=(endpoint, d, dim, w, start, hold, q)) for d, w in plan]
    [p.start() for p in procs]
    res, ready, t_begin = {}, 0, time.time()
    t0 = wall = None
    try:
        while len(res) < len(procs):
            try:
                kind, index, dev, payload = q.get(timeout=1.0)
            except Exception:
                if [p for p in procs if p.exitcode not in (None, 0)] or time.time() - t_begin > timeout:
                    raise RuntimeError(f"benchmark workers failed or timed out (exit codes {[p.exitcode for p in procs]})")
                continue
            if kind == "error":
                raise RuntimeError(f"worker {index} on {dev} failed: {payload}")
            if kind == "ready":
                ready += 1
                if ready == len(procs):                              # every worker is attached and warm: start them together
                    if on_start is not None:
                        on_start()
                    t0 = time.time()
                    start.set()
            else:
                res[(dev, index)] = payload
        wall = time.time() - t0
        mem = gpu_memory()
    finally:
        hold.set()
        start.set()
        for p in procs:
            p.join(timeout=60)
            if p.is_alive():
                p.kill()
    return res, wall, mem


def summarize(name, cfg, res, wall, mem, before, after, slots):
    workers = list(res.values())
    repeats = len(workers[0]["passes"])
    per_pass = [sum(w["units"] * w["work"] for w in workers) / max(w["passes"][r] for w in workers) for r in range(repeats)]   # products per second, pass by pass
    rates = [w["units"] / statistics.mean(w["passes"]) for w in workers]
    aligned = [w for w in workers if w["offset"] == 0 and w["work"] == 1]
    run = {"placement": name, **cfg, "workers": len(workers), "repeats": repeats, "wall_seconds": wall,
           "products_per_second": statistics.mean(per_pass), "products_per_second_stdev": statistics.stdev(per_pass) if repeats > 1 else 0.0,
           "seconds_per_unit": statistics.mean(statistics.mean(w["passes"]) / w["units"] for w in workers),
           "seconds_per_unit_stdev": statistics.mean(statistics.stdev(w["passes"]) / w["units"] if repeats > 1 else 0.0 for w in workers),
           "worker_units_per_second": rates, "fairness_min_over_max": min(rates) / max(rates),
           "units_completed": [w["units"] * repeats for w in workers],
           "bad_tensors": sum(w["bad_tensors"] for w in workers), "peak_worker_bytes": max(w["peak_worker_bytes"] for w in workers),
           "fingerprints_agree": len({round(w["fingerprint"], 6) for w in aligned}) <= 1, "output_fingerprint": aligned[0]["fingerprint"] if aligned else None,
           "gpu_used_bytes": mem}
    if "acquire" in workers[0]:
        run.update(worker_device_syncs=sum(w["device_syncs"] for w in workers), ready_pending=sum(w["ready_pending"] for w in workers),
                   acquire_seconds_per_unit=statistics.mean(w["acquire"]["mean"] or 0.0 for w in workers),
                   acquire_p99=max(w["acquire"]["p99"] or 0.0 for w in workers), prefetch_sent=sum(w["prefetch_sent"] for w in workers),
                   prefetch_dropped=sum(w["prefetch_dropped"] for w in workers))
    if after is not None:
        d = lambda k: sum(o[k] - b[k] for o, b in zip(after, before))
        pool = lambda k: sum(o.get("pool", {}).get(k, 0) - b.get("pool", {}).get(k, 0) for o, b in zip(after, before))
        waits = [o["wait_seconds"] for o in after if o.get("wait_seconds", {}).get("count")]
        xfer = [o["transfer_seconds"] for o in after if o.get("transfer_seconds", {}).get("count")]
        run.update(owners=len(after), owners_intact=all(o["verify"]["intact"] for o in after), source_bytes_per_owner=[o["source_bytes"] for o in after],
                   slot_pool_bytes_per_owner=after[0].get("slot_bytes", 0) * len(after[0]["pool"]["slots"]) if "pool" in after[0] else 0,
                   owner_allocated_bytes=[o["memory"]["allocated"] for o in after], owner_allocation_growth=[o["memory"]["allocated"] - b["memory"]["allocated"] for o, b in zip(after, before)],
                   owner_device_syncs=d("device_syncs") if "pool" in after[0] else 0, quarantined_slots=sum(o["quarantined_slots"] for o in after),
                   peer_bytes=d("peer_bytes"), bytes_transferred=d("bytes_transferred"), transfers=d("transfers") if "pool" in after[0] else 0,
                   copies=d("copies") if "pool" in after[0] else 0, coalesced=pool("coalesced"), prefetch_used=pool("prefetch_used"),
                   prefetch_cancelled=pool("prefetch_cancelled"), cancelled_fills=pool("cancelled_fills"),
                   deferred_fills=d("deferred_fills") if "pool" in after[0] else 0, starvation_holds=d("starvation_holds") if "pool" in after[0] else 0,
                   bytes_from=[[x - y for x, y in zip(o["bytes_from"], b["bytes_from"])] for o, b in zip(after, before)] if "pool" in after[0] else None,
                   wait_p50=max((w["p50"] for w in waits), default=None), wait_p99=max((w["p99"] for w in waits), default=None),
                   wait_max=max((w["max"] for w in waits), default=None), wait_mean=statistics.mean(w["mean"] for w in waits) if waits else None,
                   transfer_p50=max((w["p50"] for w in xfer), default=None), transfer_max=max((w["max"] for w in xfer), default=None),
                   transfer_seconds_total=d("fill_seconds"),
                   materialization_GiB_per_s=(d("bytes_transferred") / 2 ** 30 / d("fill_seconds")) if d("fill_seconds") else None)   # all bytes over summed transfer time: not a link bandwidth
    return run


def overlap(transfers, computes):
    """Seconds of transfer time during which a compute interval was also running, and the total transfer time."""
    tot = ov = 0.0
    for a, b in transfers:
        tot += b - a
        ov += sum(max(0.0, min(b, d) - max(a, c)) for c, d in computes)
    return ov, tot


def chrome_trace(path, owners, workers):
    """Write a Chrome / Perfetto trace: transfers per owner slot, acquire and compute intervals per worker. -> overlap summary."""
    ev, summary = [], {}
    t0 = min([e["start"] for e in owners if "start" in e] + [e.get("start", e.get("acquired")) for es in workers.values() for e in es], default=0.0)
    us = lambda t: (t - t0) * 1e6
    for e in owners:
        if e["kind"] == "transfer":
            ev.append({"name": e["unit"], "cat": "transfer", "ph": "X", "pid": f"owner {e['owner']}", "tid": f"slot {e['slot']}", "ts": us(e["start"]), "dur": us(e["end"]) - us(e["start"])})
    for key, es in workers.items():
        prev = 0.0
        comp = []
        for e in es:
            if e["kind"] == "acquire":
                ev.append({"name": "acquire " + ",".join(e["units"]), "cat": "wait", "ph": "X", "pid": key, "tid": "host: acquire", "ts": us(e["start"]), "dur": us(e["end"]) - us(e["start"])})
            else:
                a = max(prev, e["acquired"])                         # device work on a unit starts after the previous unit's and after the lease
                comp.append((a, e["end"]))
                ev.append({"name": ",".join(e["units"]), "cat": "compute", "ph": "X", "pid": key, "tid": "device: compute", "ts": us(a), "dur": us(e["end"]) - us(a)})
                prev = e["end"]
        summary[key] = comp
    json.dump({"traceEvents": ev, "displayTimeUnit": "ms"}, open(path, "w"))
    return summary


def run(args):
    write_checkpoint(args.dir, args.layers, args.dim)
    t0 = time.time()
    units = prefix_units(["layers.*"])
    manifest = build_manifest(checkpoint_source(args.dir), units=units)
    report = {"schema": accept.SCHEMA, "provenance": provenance(), "checkpoint_bytes": manifest.total_bytes, "units": len(manifest.units), "unit_bytes": manifest.max_unit_bytes(),
              "manifest_seconds": time.time() - t0, "repeats": args.repeats, "slots": args.slots, "shared_device": args.shared_device, "backends": args.backends, "runs": [], "layouts": {}}
    devs = args.devices
    shared = args.shared_device
    L = len(manifest.units)
    endpoint = args.endpoint or os.path.join(args.dir, "ep")
    wmax = max(args.workers)

    def worker(index, offset=0, work=1, depth=0, verify=True, private=None, trace=False):
        return {"index": index, "offset": offset % L, "work": work, "depth": depth, "repeats": args.repeats, "verify": verify, "private": private,
                "manifest": manifest if private else None, "trace": trace}

    def measure(name, cfg, plan, slots=0, serving=True):
        window = {}                                                  # the owners' counters and latency samples cover the timed passes only
        res, wall, mem = run_workers(endpoint, args.dim, plan, args.worker_timeout,
                                     (lambda: window.update(before=status(endpoint, reset=True)["owners"])) if serving else None)
        after = status(endpoint, verify=True)["owners"] if serving else None
        r = summarize(name, cfg, res, wall, mem, window.get("before"), after, slots)
        report["runs"].append(r)
        print(json.dumps({k: v for k, v in r.items() if k not in ("gpu_used_bytes", "bytes_from", "worker_units_per_second", "units_completed", "owner_allocated_bytes")}), flush=True)
        return res

    base = {"layout": None, "delivery": None, "transport": None, "prefetch_depth": 0, "schedule": "aligned", "workers_per_device": 1, "idle_owners": 0}
    # ---- one GPU: private copies against one shared copy
    for W in sorted(set(args.workers)):
        if W * manifest.total_bytes < 0.8 * torch.cuda.mem_get_info(devs[0])[0] or W == 1:
            measure("private_copies", {**base, "workers_per_device": W}, [(devs[0], worker(i, private=args.dir)) for i in range(W)], serving=False)
        else:
            report.setdefault("skipped", []).append(f"private_copies x{W}: {W} copies of {manifest.total_bytes} bytes do not fit {devs[0]}")
    t0 = time.time()
    with Service.from_checkpoint(args.dir, Placement.shared_resident(devs[0]), manifest=manifest).start(endpoint):
        load = time.time() - t0
        for W in sorted(set(args.workers)):
            measure("shared_resident", {**base, "workers_per_device": W, "load_seconds": load}, [(devs[0], worker(i)) for i in range(W)])
    # ---- several GPUs: a full copy on each
    if len(devs) > 1 and not shared:
        t0 = time.time()
        with Service.from_checkpoint(args.dir, Placement.replicated(devs), manifest=manifest).start(endpoint):
            load = time.time() - t0
            for W in sorted(set(args.workers)):
                measure("replicated", {**base, "workers_per_device": W, "load_seconds": load}, [(d, worker(i)) for d in devs for i in range(W)])
    # ---- shards
    counts = sorted(n for n in {2, 4, len(devs)} if 2 <= n <= len(devs)) if not shared else [args.shared_owners]
    for backend, n in [(bk, n) for bk in args.backends for n in counts]:
        use = devs[:n] if not shared else [devs[0]] * n
        targets = use if not shared else use[:1]                     # devices that get workers
        for layout, delivery in VARIANTS:
            name = f"sharded_stream x{n}"
            pl = Placement.sharded_stream(use, backend=backend, slots=args.slots, layout=layout, delivery=delivery, allow_shared_device=shared)
            t0 = time.time()
            with Service.from_checkpoint(args.dir, pl, manifest=manifest, options={"trace": True}).start(endpoint) as svc:
                load = time.time() - t0
                report["layouts"][f"x{n} {layout}"] = svc.plan.layout
                cfg = {**base, "layout": layout, "delivery": delivery, "transport": backend, "load_seconds": load}
                for depth in (0, 1):                                 # one worker per owner device, every owner busy
                    measure(name, {**cfg, "prefetch_depth": depth}, [(d, worker(0, depth=depth)) for d in targets])
                if (layout, delivery) in (VARIANTS[0], VARIANTS[-1]):    # concurrency, on the new path and on the first version's
                    for W in sorted(set(args.workers) - {1}):
                        measure(name, {**cfg, "prefetch_depth": 1, "workers_per_device": W}, [(d, worker(i, depth=1)) for d in targets for i in range(W)])
                        measure(name, {**cfg, "prefetch_depth": 1, "workers_per_device": W, "schedule": "staggered"},
                                [(d, worker(i, offset=(i * L) // W + k, work=1 + i % 2, depth=1)) for k, d in enumerate(targets) for i in range(W)])
                    if n == counts[-1] and n > 1 and not shared:     # only the first device has workers: every other owner is an idle source
                        measure(name, {**cfg, "prefetch_depth": 1, "workers_per_device": wmax, "schedule": "staggered", "idle_owners": n - 1},
                                [(use[0], worker(i, offset=(i * L) // wmax, work=1 + i % 2, depth=1)) for i in range(wmax)])
                if (layout, delivery) == VARIANTS[0] and n == counts[-1] and args.trace and backend == args.backends[0]:      # a traced pass: not a timing
                    owner_trace(endpoint)
                    saved, report["runs"] = report["runs"], []
                    res = measure(name + " (traced)", {**cfg, "prefetch_depth": 1}, [(d, worker(0, depth=1, verify=False, trace=True)) for d in targets])
                    report["runs"] = saved
                    own = owner_trace(endpoint)
                    wk = {f"worker {i} on {d}": r.get("trace", []) for (d, i), r in res.items()}
                    comp = chrome_trace(args.trace, own, wk)
                    tr = [(e["start"], e["end"]) for e in own if e["kind"] == "transfer"]
                    ov = tot = 0.0
                    for rank, d in enumerate(targets):               # an owner's transfers against the computation on its own device
                        o, t = overlap([(e["start"], e["end"]) for e in own if e["kind"] == "transfer" and e["owner"] == rank],
                                       [iv for key, c in comp.items() if key.endswith(f" on {d}") for iv in c])
                        ov, tot = ov + o, tot + t
                    report["trace"] = {"file": os.path.abspath(args.trace), "placement": name, "layout": layout, "delivery": delivery, "transport": backend, "transfers": len(tr),
                                       "transfer_seconds": tot, "transfer_seconds_overlapping_compute": ov, "overlap_fraction": (ov / tot) if tot else None,
                                       "note": "overlap of transfer intervals (owner, submit to observed completion) with compute intervals (worker, observed by polling "
                                               "completion events); an overlap is not by itself a throughput gain"}
                    print(json.dumps({"trace": report["trace"]}), flush=True)
    res = {round(r["output_fingerprint"], 5) for r in report["runs"] if r["output_fingerprint"] is not None}
    report["same_fingerprint_in_every_placement"] = len(res) == 1    # mean |output|: a scalar fingerprint, not output equality. Exactness of the weights is `bad_tensors` == 0
    report["comparisons"] = accept.comparisons(report)
    report["rejected"] = accept.synthetic(report, len(devs) if not shared else None)
    json.dump(report, open(os.path.join(args.dir, "report.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in ("runs", "provenance", "layouts")}, indent=1))
    if report["rejected"]:                                           # a finished benchmark with a wrong result is a failed benchmark
        raise SystemExit("NOT accepted: " + "; ".join(report["rejected"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--layers", type=int, default=32)
    ap.add_argument("--dim", type=int, default=16384)
    ap.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1"])
    ap.add_argument("--slots", type=int, default=4, help="slots per sharded owner (the bounded pool: slots x the largest unit)")
    ap.add_argument("--repeats", type=int, default=5, help="timed passes over the units per configuration")
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2], help="workers per owner device to measure")
    ap.add_argument("--trace", default=None, help="write a Chrome / Perfetto trace of one traced pass (per-parameter layout, event delivery) to this file")
    ap.add_argument("--backends", nargs="+", default=["peer"], help="transfer backends of the sharded placements to measure: peer, nvshmem")
    ap.add_argument("--shared-device", action="store_true", help="single-GPU smoke test: every owner on the first device")
    ap.add_argument("--shared-owners", type=int, default=2)
    ap.add_argument("--worker-timeout", type=float, default=1800.0)
    ap.add_argument("--endpoint", default=None, help="where the cohort's sockets go (default <dir>/ep; unix socket paths are limited to about 100 bytes)")
    run(ap.parse_args())
