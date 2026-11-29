"""Synthetic checkpoint benchmark: storage, transfer and lease costs at real sizes, without a model's arithmetic in the way.

    python benchmarks/synthetic.py --dir /tmp/pp-synth --layers 32 --dim 16384 --devices cuda:0 cuda:1 [cuda:2 ...]

Writes `layers` fp16 matrices of dim x dim to safetensors files (once), then for each placement serves them and lets one worker process per
owner device walk every unit in order, twice, doing one matrix product per unit. Reports, per placement: manifest and load time, bytes
held per owner, time per unit (acquire + compute + release), transfer rate between owners, prefetch effect, and whether every
materialized unit carried the manifest's checksum (that is the exactness evidence; the reported output value is only a scalar
fingerprint, mean |output|). Numbers are for this machine and this access pattern only.
"""
import argparse
import json
import multiprocessing as mp
import os
import time

import torch

import accept
from paramplane import Client, Placement, Service, build_manifest, status
from paramplane.adapters import prefix_units
from paramplane.diagnostics import provenance
from paramplane.manifest import checkpoint_source


def write_checkpoint(path, layers, dim):
    from safetensors.torch import save_file
    os.makedirs(path, exist_ok=True)
    if len([f for f in os.listdir(path) if f.endswith(".safetensors")]) == layers:
        return
    g = torch.Generator().manual_seed(0)
    for i in range(layers):
        save_file({f"layers.{i}.weight": (torch.randn(dim, dim, generator=g) / dim ** 0.5).half(), f"layers.{i}.bias": torch.randn(dim, generator=g)},
                  os.path.join(path, f"layer{i:03d}.safetensors"))


def walk(endpoint, device, dim, depth, passes, verify, out):
    """One worker process: every unit in order, `passes` times, one matrix product per unit."""
    with Client.connect(endpoint, device=device) as c:
        dev = c.backend.torch_device(c.device)
        x = torch.randn(64, dim, device=dev, dtype=torch.float16, generator=torch.Generator(device=dev).manual_seed(1))
        units = list(c.manifest.units)
        bad = 0
        if verify:                                                   # exactness first, outside the timed part
            for u in units:
                with c.use(u) as w:
                    bad += len(c.verify_unit(w))
        (x @ torch.randn(dim, dim, device=dev, dtype=torch.float16)).sum().item()        # the first product on a device pays for library start-up: not timed
        torch.cuda.synchronize(dev)
        c.stats["acquire_seconds"], c.stats["acquires"] = 0.0, 0
        t0 = time.time()
        for p in range(passes):
            for i, u in enumerate(units):
                with c.use(u) as w:
                    if depth:
                        c.prefetch(units[(i + 1) % len(units)])
                    x = torch.tanh(x @ w[u + ".weight"].T + w[u + ".bias"].half())
        torch.cuda.synchronize(dev)
        dt = time.time() - t0
        out.put((device, {"seconds_per_unit": dt / (passes * len(units)), "bad_tensors": bad, "acquire_seconds_per_unit": c.stats["acquire_seconds"] / max(c.stats["acquires"], 1),
                          "peak_worker_bytes": torch.cuda.max_memory_allocated(dev), "checksum": float(x.float().abs().mean())}))


def run(args):
    write_checkpoint(args.dir, args.layers, args.dim)
    t0 = time.time()
    manifest = build_manifest(checkpoint_source(args.dir), units=prefix_units(["layers.*"]))
    report = {"provenance": provenance(), "checkpoint_bytes": manifest.total_bytes, "units": len(manifest.units), "unit_bytes": manifest.max_unit_bytes(), "manifest_seconds": time.time() - t0, "runs": []}
    devs = args.devices
    plans = [("shared_resident", Placement.shared_resident(devs[0]), devs[:1])]
    if len(devs) > 1:
        plans.append(("replicated", Placement.replicated(devs), devs))
        for n in sorted({2, 4, len(devs)}):
            if n <= len(devs):
                plans.append((f"sharded_stream x{n}", Placement.sharded_stream(devs[:n], slots=args.slots), devs[:n]))
    endpoint = os.path.join(args.dir, "ep")
    for name, placement, use in plans:
        t0 = time.time()
        with Service.from_checkpoint(args.dir, placement, manifest=manifest).start(endpoint) as svc:
            load = time.time() - t0
            for depth in ((0, 1) if placement.mode == "sharded_stream" else (0,)):
                before = status(endpoint)["owners"]
                ctx = mp.get_context("spawn")
                q = ctx.Queue()
                procs = [ctx.Process(target=walk, args=(endpoint, d, args.dim, depth, args.passes, True, q)) for d in use]
                t1 = time.time()
                [p.start() for p in procs]
                out = {}
                try:                                                 # bounded collection: a worker that dies before reporting ends the run, it does not hang it
                    while len(out) < len(procs):
                        try:
                            dev_, res_ = q.get(timeout=1.0)
                            out[dev_] = res_
                        except Exception:
                            dead = [p for p in procs if p.exitcode not in (None, 0)]
                            if dead or time.time() - t1 > args.worker_timeout:
                                raise RuntimeError(f"benchmark workers failed or timed out (exit codes {[p.exitcode for p in procs]})")
                finally:
                    for p in procs:
                        p.join(timeout=10)
                        if p.is_alive():
                            p.kill()
                wall = time.time() - t1
                owners = status(endpoint, verify=True)["owners"]
                delta = lambda k: sum(o[k] - b[k] for o, b in zip(owners, before))
                moved, fill = delta("peer_bytes"), delta("fill_seconds")
                run_ = {"placement": name, "prefetch_depth": depth, "owners": len(owners), "workers": len(use), "load_seconds": load, "wall_seconds": wall,
                        "source_bytes_per_owner": owners[0]["source_bytes"], "slot_pool_bytes_per_owner": owners[0].get("slot_bytes", 0) * args.slots if placement.mode == "sharded_stream" else 0,
                        "seconds_per_unit": sum(v["seconds_per_unit"] for v in out.values()) / len(out), "acquire_seconds_per_unit": sum(v["acquire_seconds_per_unit"] for v in out.values()) / len(out),
                        "bad_tensors": sum(v["bad_tensors"] for v in out.values()), "owners_intact": all(o["verify"]["intact"] for o in owners),
                        "peer_bytes": moved,
                        "materialization_GiB_per_s": (delta("bytes_transferred") / 2 ** 30 / fill) if fill else None,   # local and peer bytes over whole fill time: not a link bandwidth
                        "same_fingerprint_on_every_device": len({round(v["checksum"], 6) for v in out.values()}) == 1,
                        "output_fingerprint": next(iter(out.values()))["checksum"], "peak_worker_bytes": max(v["peak_worker_bytes"] for v in out.values())}
                report["runs"].append(run_)
                print(json.dumps(run_), flush=True)
    res = {round(r["output_fingerprint"], 5) for r in report["runs"]}
    report["same_fingerprint_in_every_placement"] = len(res) == 1    # mean |output|: a scalar fingerprint, not output equality. Exactness of the weights is `bad_tensors` == 0
    report["rejected"] = accept.synthetic(report, len(devs))
    json.dump(report, open(os.path.join(args.dir, "report.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in ("runs", "provenance")}))
    if report["rejected"]:                                           # a finished benchmark with a wrong result is a failed benchmark
        raise SystemExit("NOT accepted: " + "; ".join(report["rejected"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--layers", type=int, default=32)
    ap.add_argument("--dim", type=int, default=16384)
    ap.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1"])
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--worker-timeout", type=float, default=900.0)
    run(ap.parse_args())
