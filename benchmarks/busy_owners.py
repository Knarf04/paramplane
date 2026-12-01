"""All owners busy: one Bamba worker process on every owner's GPU at once, so that every GPU is both computing and a source for
the others (OPTIMIZATION.md: do single-worker gains survive source and link contention?).

    python benchmarks/busy_owners.py --dir /data/bamba --devices cuda:0 cuda:1 cuda:2 cuda:3 --out results/busy

For each transfer backend and layout (event delivery): `aligned` workers (every worker consumes the text in blocks of 64 tokens,
released together) and `staggered` workers (blocks of 64, 48, 96, 32: different rates and different layers at any moment).
Reported: tokens per second of all workers over `--repeats` passes with the spread, per-worker rates, the owners' parameter-wait
p50 / p99, physical GPU memory, and each worker's logits against a resident pass (cross-process tolerance, benchmarks/accept.py).
Run it once without MPS and once inside an MPS daemon to compare; the report records which.
"""
import argparse
import json
import os
import subprocess
import sys

os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")
import torch

import accept
import bamba_real as br
from paramplane import Client, Manifest, Placement, Service, build_manifest, status
from paramplane.adapters import bamba_stepping
from paramplane.diagnostics import provenance
from paramplane.manifest import checkpoint_source


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1", "cuda:2", "cuda:3"])
    ap.add_argument("--tokens", type=int, default=1536)
    ap.add_argument("--text", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "DESIGN.md"))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--backends", nargs="+", default=["peer", "nvshmem"])
    ap.add_argument("--layouts", nargs="+", default=["param", "flat", "range"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", default=None)
    ap.add_argument("--phase", default="all", choices=("all", "base"))
    ap.add_argument("--no-pin", action="store_true", help="do not give every worker a CPU core of its own (see below)")
    a = ap.parse_args()
    from transformers import AutoConfig, AutoTokenizer
    os.makedirs(a.out, exist_ok=True)
    cfg = AutoConfig.from_pretrained(a.dir)
    ids = AutoTokenizer.from_pretrained(a.dir)(open(a.text).read(), add_special_tokens=True)["input_ids"][:a.tokens]
    adapter = bamba_stepping(cfg)
    endpoint = a.endpoint or os.path.join(a.dir, "ep")
    base, mf = os.path.join(a.out, "resident_logits.pt"), os.path.join(a.out, "manifest.json")
    dev = a.devices[0]
    if a.phase == "base":                                            # a separate process: resident logits, and its GPU memory ends with it
        manifest = build_manifest(checkpoint_source(a.dir), units=adapter.units)
        open(mf, "w").write(manifest.to_json())
        with Service.from_checkpoint(a.dir, Placement.shared_resident(dev), manifest=manifest).start(endpoint), Client.connect(endpoint, device=dev) as c:
            model = c.wrap(adapter, execution="fp32_reference", prefetch_depth=1)
            torch.save(model.stepper().consume(ids, "all").cpu(), base)
        return
    if not (os.path.exists(base) and os.path.exists(mf)):
        subprocess.check_call([sys.executable] + sys.argv + ["--phase", "base"])
    manifest = Manifest.from_json(open(mf).read())
    # Host hygiene. Unpinned, two worker processes on different GPUs were measured to slow each other by up to half through CPU
    # scheduling alone (no transfers involved). Every worker therefore gets a core of its own, and this process (whose affinity
    # the owner processes inherit) keeps off those cores.
    pinned = None
    if not a.no_pin:
        cpus = sorted(os.sched_getaffinity(0))
        reserve = cpus[:4 * len(a.devices)]
        if len(cpus) >= 2 * len(reserve):
            pinned = reserve
            os.environ["PP_PIN_WORKERS"] = ",".join(map(str, reserve))
            os.sched_setaffinity(0, set(cpus) - set(reserve))
    mps = os.path.exists(os.path.join(os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "/nonexistent"), "control"))
    report = {"provenance": provenance(), "mps": mps, "worker_cores": pinned, "checkpoint": manifest.identity, "tokens": len(ids), "repeats": a.repeats, "slots": a.slots, "owners": len(a.devices), "runs": []}
    blocks = (64, 48, 96, 32)

    def worker(i, block):
        return {"index": i, "block": block, "depth": 1, "passes": a.repeats, "base": base}

    def run(name, cfg_run, plan, ep):
        win = {}
        res, mem = br.run_concurrent(plan, a.dir, ids, 3600.0, lambda: win.update(b=status(ep, reset=True)["owners"]))
        r = br.concurrent_summary(name, cfg_run, res, mem, br.owner_view(ep, win["b"]))
        r["accepted"] = r["max_abs_dlogit_vs_resident"] <= accept.MAX_CROSS_PROCESS_DLOGIT and r["argmax_identical_to_resident"] and all(o["intact"] for o in r["owners"]) \
            and not r["quarantined_slots"] and not any(r["owner_allocation_growth"])
        report["runs"].append(r)
        print(f"{name:16s} {str(cfg_run.get('transport')):7s} {str(cfg_run.get('layout')):6s} {cfg_run['schedule']:9s} {r['tokens_per_second']:7.0f} ± {r['tokens_per_second_stdev']:<5.0f} tok/s  per worker "
              f"{[round(v) for v in r['worker_tokens_per_second']]}  wait p50 {1e3 * (r.get('wait_p50') or 0):.2f} p99 {1e3 * (r.get('wait_p99') or 0):.1f} ms  "
              f"gpu {max(r['gpu_used_bytes'].values()) / 2 ** 30:.1f} GiB  accepted {r['accepted']}", flush=True)
        json.dump(report, open(os.path.join(a.out, "summary.json"), "w"), indent=1)

    print(f"MPS: {'on' if mps else 'off'}; workers pinned to their own cores: {pinned is not None}", flush=True)
    basecfg = {"layout": None, "delivery": None, "transport": None, "prefetch_depth": 1, "idle_owners": 0, "workers_per_device": 1}
    with Service.from_checkpoint(a.dir, Placement.replicated(a.devices), manifest=manifest).start(endpoint):      # the resident reference at the same occupancy: a full copy and a worker on every GPU
        for schedule in ("aligned", "staggered"):
            run("replicated", {**basecfg, "schedule": schedule}, [(endpoint, d, worker(0, 64 if schedule == "aligned" else blocks[j % 4])) for j, d in enumerate(a.devices)], endpoint)
    for backend in a.backends:
        for layout in a.layouts:
            pl = Placement.sharded_stream(a.devices, backend=backend, slots=a.slots, layout=layout, delivery="event")
            with Service.from_checkpoint(a.dir, pl, manifest=manifest).start(endpoint):
                for schedule in ("aligned", "staggered"):
                    run(f"sharded x{len(a.devices)}", {**basecfg, "layout": layout, "delivery": "event", "transport": backend, "schedule": schedule},
                        [(endpoint, d, worker(0, 64 if schedule == "aligned" else blocks[j % 4])) for j, d in enumerate(a.devices)], endpoint)
    bad = [r for r in report["runs"] if not r["accepted"]]
    print(json.dumps({"runs": len(report["runs"]), "not_accepted": len(bad)}))
    if bad:
        raise SystemExit("NOT accepted: " + "; ".join(f"{r['placement']} {r.get('transport')} {r.get('layout')} {r['schedule']}" for r in bad))


if __name__ == "__main__":
    main()
