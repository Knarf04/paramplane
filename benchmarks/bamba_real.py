"""A real checkpoint through the package: Bamba-9B-v2 (transformers BambaForCausalLM), stepping adapter, fp32_reference execution.

    python benchmarks/bamba_real.py --dir /data/bamba --devices cuda:0 cuda:1 cuda:2 cuda:3 --reference-device cuda:7

Downloads the checkpoint if `--dir` has none. Then:
 (1) the checkpoint's own fp32 forward on a text, once, as the reference;
 (2) one worker: the stepping adapter on weights served resident and sharded over 2 and 4 GPUs, for both source layouts (param, flat),
     both deliveries (event, sync) and prefetch depth 0 and 1: agreement with the reference, equality between placements (same process,
     same device: expected bit for bit), time per token over repeated passes, worker memory, the owners' wait and transfer times;
 (3) concurrent workers (separate processes, DESIGN.md §17.6): W workers on one GPU with a private copy each against W workers on one
     shared copy; W workers per device on shards, new path (param, event) against the first version's (flat, sync), aligned (same
     block size, same start) and staggered (different block sizes, so different rates and different units at any moment), and with
     workers on the first device only (idle source owners). Reported: tokens per second of all workers, per-worker rates, physical
     GPU memory, parameter-wait latency, transfer bytes by source.

`--smoke` replaces the checkpoint by a small random Bamba and random token ids and puts every owner on the first device: a test of
this script on one GPU, whose numbers mean nothing.

Measured on 8 x H200 (2026-11-28, first version): the adapter's logits are the same in every placement and equal to the research
forward it was ported from; against the library's forward they differ by at most 6e-4 with TRITON_F32_DEFAULT=ieee and by 0.065
without it (the library's kernels then use approximate fp32 operations; the adapter's result does not change).
"""
import argparse
import json
import multiprocessing as mp
import os
import statistics
import subprocess
import time

os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")      # before Triton loads: exact fp32 in the library's own kernels (the reference forward).
                                                         # Without it the reference itself moves by 0.065 in its largest logit on this text.
import torch
import torch.nn.functional as F

import accept
from paramplane import Client, Placement, Service, build_manifest, status
from paramplane.adapters import bamba_stepping
from paramplane.diagnostics import provenance
from paramplane.manifest import checkpoint_source

REPO = "ibm-ai-platform/Bamba-9B-v2"
VARIANTS = accept.VARIANTS


def split_reference(model, d0, d1):
    """Place the library model on two GPUs (first half of the layers and the embedding on d0, the rest on d1) for machines where the
    fp32 model does not fit one GPU. The arithmetic is the library's own; hooks move each layer's inputs to its device and make
    that device current (the library's Triton scan runs on the current CUDA device)."""
    inner = model.model
    layers = inner.layers
    half = len(layers) // 2

    def mv(x, d):
        if torch.is_tensor(x):
            return x.to(d)
        if isinstance(x, (list, tuple)):
            return type(x)(mv(v, d) for v in x)
        if isinstance(x, dict):
            return {k: mv(v, d) for k, v in x.items()}
        return x

    def pre(mod, args, kwargs):
        d = next(mod.parameters()).device
        torch.cuda.set_device(d)
        return mv(args, d), mv(kwargs, d)

    for name, child in inner.named_children():
        if name != "layers":
            child.to(d1 if name == "final_layernorm" else d0)
    for i, layer in enumerate(layers):
        layer.to(d0 if i < half else d1)
        layer.register_forward_pre_hook(pre, with_kwargs=True)
    inner.final_layernorm.register_forward_pre_hook(pre, with_kwargs=True)
    model.lm_head.to(d1)
    model.lm_head.register_forward_pre_hook(pre, with_kwargs=True)
    return model


def gpu_memory():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"], timeout=30).decode()
        return {line.split(",")[0].strip(): int(line.split(",")[1]) * 2 ** 20 for line in out.strip().splitlines()}
    except Exception:
        return None


def process_gpu_bytes(device, pid=None):
    """Physical memory of one process on one GPU (nvidia-smi). This is what a worker really costs there: its PyTorch allocator's
    reservation, its CUDA context and whatever its kernels allocate outside PyTorch (the mamba_ssm Triton chunk scan takes about
    10 GiB per process on first use: measured, see README)."""
    try:
        uuid = "GPU-" + str(torch.cuda.get_device_properties(torch.device(device)).uuid)
        out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory,gpu_uuid", "--format=csv,noheader,nounits"], timeout=30).decode()
        rows = [[x.strip() for x in l.split(",")] for l in out.strip().splitlines() if l.strip()]
        return sum(int(m) for p, m, u in rows if int(p) == (pid or os.getpid()) and u == uuid) * 2 ** 20
    except Exception:
        return None


def base_phase(a, cfg, ids, adapter, out_path, base_file):
    """A fresh single-worker process on one resident copy: the resident logits the concurrent workers are compared with, and
    what one worker process takes from its GPU. (Run by the concurrent phase when these are not at hand.)"""
    from paramplane import Manifest
    mf = out_path + ".manifest.json"
    if os.path.exists(mf):
        manifest = Manifest.from_json(open(mf).read())
    else:
        manifest = build_manifest(checkpoint_source(a.dir), units=adapter.units, meta={"repo": REPO if not a.smoke else "random-smoke", "adapter": adapter.id})
        open(mf, "w").write(manifest.to_json())
    dev = a.devices[0]
    endpoint = (a.endpoint or os.path.join(a.dir, "ep")) + "b"
    with Service.from_checkpoint(a.dir, Placement.shared_resident(dev), manifest=manifest).start(endpoint):
        with Client.connect(endpoint, device=dev, expected_checkpoint=manifest.identity) as c:
            model = c.wrap(adapter, execution="fp32_reference", prefetch_depth=1)
            lg = model.stepper().consume(ids, "all").cpu()
            torch.cuda.synchronize(dev)
            if not os.path.exists(base_file):
                torch.save(lg, base_file)
            json.dump({"worker_process_bytes": process_gpu_bytes(dev), "worker_reserved_bytes": torch.cuda.max_memory_reserved(dev)}, open(out_path + ".worker_bytes.json", "w"))


def owner_view(endpoint, before=None):
    """What the owners measured since `before` (a status taken with reset=True)."""
    owners = status(endpoint, verify=True)["owners"]
    d = (lambda k: sum(o.get(k, 0) - b.get(k, 0) for o, b in zip(owners, before))) if before else (lambda k: sum(o.get(k, 0) for o in owners))
    pool = lambda k: sum(o.get("pool", {}).get(k, 0) - (b.get("pool", {}).get(k, 0) if before else 0) for o, b in zip(owners, before or owners))
    waits = [o["wait_seconds"] for o in owners if o.get("wait_seconds", {}).get("count")]
    xfer = [o["transfer_seconds"] for o in owners if o.get("transfer_seconds", {}).get("count")]
    return {"owners": [{"device": o["device"], "source_GiB": o["source_bytes"] / 2 ** 30, "intact": o["verify"]["intact"], "peer_GiB": o["peer_bytes"] / 2 ** 30,
                        "fills": o.get("pool", {}).get("fills", 0), "prefetch_used": o.get("pool", {}).get("prefetch_used", 0), "bytes_from": o.get("bytes_from"),
                        "allocated_GiB": o["memory"]["allocated"] / 2 ** 30, "sessions_total": o["sessions_total"], "transfers": o.get("transfers", 0)} for o in owners],
            "owner_device_syncs": d("device_syncs") if "pool" in owners[0] else 0, "quarantined_slots": sum(o["quarantined_slots"] for o in owners),
            "owner_allocation_growth": [o["memory"]["allocated"] - b["memory"]["allocated"] for o, b in zip(owners, before)] if before else [],
            "transfers": d("transfers"), "peer_bytes": d("peer_bytes"), "deferred_fills": d("deferred_fills"), "coalesced": pool("coalesced"),
            "prefetch_used": pool("prefetch_used"), "prefetch_cancelled": pool("prefetch_cancelled"), "starvation_holds": d("starvation_holds"),
            "wait_p50": max((w["p50"] for w in waits), default=None), "wait_p99": max((w["p99"] for w in waits), default=None),
            "wait_max": max((w["max"] for w in waits), default=None), "transfer_p50": max((w["p50"] for w in xfer), default=None),
            "transfer_max": max((w["max"] for w in xfer), default=None)}


def concurrent_worker(endpoint, device, cfg_dir, ids, w, start, hold, out):
    """One worker process of the concurrent runs. w: index, block, depth, passes, base (file with the resident logits)."""
    try:
        if os.environ.get("PP_PIN_WORKERS"):                         # measurement hygiene: PP_PIN_WORKERS = "c0,c1,...": one CPU core of its own per worker
            cores = [int(c) for c in os.environ["PP_PIN_WORKERS"].split(",")] if "," in os.environ["PP_PIN_WORKERS"] else sorted(os.sched_getaffinity(0))
            os.sched_setaffinity(0, {cores[(torch.device(device).index * 4 + w["index"]) % len(cores)]})
        from transformers import AutoConfig
        adapter = bamba_stepping(AutoConfig.from_pretrained(cfg_dir))
        with Client.connect(endpoint, device=device, worker=f"w{w['index']}@{device}") as c:
            model = c.wrap(adapter, execution="fp32_reference", prefetch_depth=w["depth"])
            model.stepper(block=w["block"]).consume(ids[:max(128, 2 * w["block"])], "all")      # warm-up (kernel compilation)
            torch.cuda.synchronize(device)
            c.stats.update(device_syncs=0, ready_pending=0)
            torch.cuda.reset_peak_memory_stats(device)
            out.put(("ready", w["index"], device, None))
            start.wait()
            times, lg = [], None
            for _ in range(w["passes"]):
                t0 = time.time()
                lg = model.stepper(block=w["block"]).consume(ids, "all")
                lg = lg.cpu()                                        # the pass's result is read here
                times.append(time.time() - t0)
            base = torch.load(w["base"])
            res = {"passes": times, "tokens": len(ids), "block": w["block"], "max_abs_dlogit_vs_resident": float((lg - base).abs().max()),
                   "argmax_identical": bool(torch.equal(lg.argmax(-1), base.argmax(-1))), "device_syncs": c.stats["device_syncs"], "ready_pending": c.stats["ready_pending"],
                   "peak_bytes": torch.cuda.max_memory_allocated(device), "reserved_bytes": torch.cuda.max_memory_reserved(device), "process_bytes": process_gpu_bytes(device)}
            out.put(("done", w["index"], device, res))
            hold.wait(timeout=300)
    except BaseException as e:
        out.put(("error", w.get("index"), device, repr(e)))
        raise


def run_concurrent(plan, cfg_dir, ids, timeout, on_start=None):
    """plan: [(endpoint, device, worker config)]. on_start: called when every worker is warm, just before they are released.
    -> ({(endpoint, device, index): result}, physical memory by GPU)."""
    ctx = mp.get_context("spawn")
    q, start, hold = ctx.Queue(), ctx.Event(), ctx.Event()
    procs = [ctx.Process(target=concurrent_worker, args=(ep, d, cfg_dir, ids, w, start, hold, q)) for ep, d, w in plan]
    [p.start() for p in procs]
    res, ready, t_begin, mem = {}, 0, time.time(), None
    try:
        while len(res) < len(procs):
            try:
                kind, index, dev, payload = q.get(timeout=1.0)
            except Exception:
                if [p for p in procs if p.exitcode not in (None, 0)] or time.time() - t_begin > timeout:
                    raise RuntimeError(f"concurrent workers failed or timed out (exit codes {[p.exitcode for p in procs]})")
                continue
            if kind == "error":
                raise RuntimeError(f"worker {index} on {dev} failed: {payload}")
            if kind == "ready":
                ready += 1
                if ready == len(procs):
                    if on_start is not None:
                        on_start()
                    start.set()
            else:
                res[(dev, index, len(res))] = payload
        mem = gpu_memory()
    finally:
        hold.set()
        start.set()
        for p in procs:
            p.join(timeout=120)
            if p.is_alive():
                p.kill()
    return res, mem


def concurrent_summary(name, cfg, res, mem, view):
    ws = list(res.values())
    passes = len(ws[0]["passes"])
    per_pass = [sum(w["tokens"] for w in ws) / max(w["passes"][r] for w in ws) for r in range(passes)]
    rates = [w["tokens"] / statistics.mean(w["passes"]) for w in ws]
    return {"placement": name, **cfg, "workers": len(ws), "passes": passes, "tokens_per_second": statistics.mean(per_pass),
            "tokens_per_second_stdev": statistics.stdev(per_pass) if passes > 1 else 0.0, "worker_tokens_per_second": rates, "fairness_min_over_max": min(rates) / max(rates),
            "tokens_completed": [w["tokens"] * passes for w in ws], "max_abs_dlogit_vs_resident": max(w["max_abs_dlogit_vs_resident"] for w in ws),
            "argmax_identical_to_resident": all(w["argmax_identical"] for w in ws), "worker_device_syncs": sum(w["device_syncs"] for w in ws),
            "ready_pending": sum(w["ready_pending"] for w in ws), "worker_peak_bytes": max(w["peak_bytes"] for w in ws), "worker_reserved_bytes": max(w["reserved_bytes"] for w in ws),
            "worker_process_bytes": max((w["process_bytes"] or 0) for w in ws), "gpu_used_bytes": mem, **(view or {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1", "cuda:2", "cuda:3"])
    ap.add_argument("--reference-device", default="cuda:7", help="GPU of the library's fp32 reference forward; two GPUs as 'cuda:6,cuda:7' when the fp32 model does not fit one")
    ap.add_argument("--tokens", type=int, default=1536)
    ap.add_argument("--text", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "DESIGN.md"))
    ap.add_argument("--report", default=None, help="where to write the report (default: <dir>/report.json)")
    ap.add_argument("--save", default=None, help="save the reference and resident logits to this file")
    ap.add_argument("--research-forward", default=None, help="directory holding the research harness's hyb.py: also compare with its Stepper on a private copy (block sizes 64, 256, all)")
    ap.add_argument("--repeats", type=int, default=3, help="timed passes per configuration")
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4], help="concurrent workers per device to measure")
    ap.add_argument("--no-concurrent", action="store_true")
    ap.add_argument("--attempt-within", type=float, default=1.0, help="also attempt a sharded configuration whose memory estimate is up to this multiple of the "
                    "free memory (the estimate is conservative; an attempt that runs out of memory is recorded, not fatal)")
    ap.add_argument("--backends", nargs="+", default=["peer"], help="transfer backends of the sharded placements to measure: peer, nvshmem")
    ap.add_argument("--endpoint", default=None, help="where the cohorts' sockets go (default <dir>/ep)")
    ap.add_argument("--worker-timeout", type=float, default=3600.0)
    ap.add_argument("--phase", default="all", choices=("all", "concurrent", "base"), help="internal: the concurrent runs execute in a fresh process image, so that "
                    "no GPU memory of the single-worker runs is still held when several workers and copies must fit a device")
    ap.add_argument("--smoke", action="store_true", help="single-GPU test of this script: a small random Bamba, random ids, every owner on the first device")
    a = ap.parse_args()
    from transformers import AutoConfig, AutoModelForCausalLM
    smoke = a.smoke
    if smoke:
        if not os.path.isdir(a.dir) or not any(f.endswith(".safetensors") for f in os.listdir(a.dir)):
            from transformers import BambaConfig, BambaForCausalLM
            cfg0 = BambaConfig(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
                               attn_layer_indices=[1, 4], mamba_n_heads=16, mamba_d_head=32, mamba_d_state=16, mamba_chunk_size=64, max_position_embeddings=4096)
            torch.manual_seed(0)
            BambaForCausalLM(cfg0).half().save_pretrained(a.dir)
        cfg = AutoConfig.from_pretrained(a.dir)
        ids = torch.randint(0, cfg.vocab_size, (a.tokens,), generator=torch.Generator().manual_seed(1)).tolist()
        decode = lambda x: " ".join(map(str, x))
        eos = None
        a.reference_device = a.reference_device if "," in a.reference_device else a.devices[0]
    else:
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer
        if not os.path.isdir(a.dir) or not any(f.endswith(".safetensors") for f in os.listdir(a.dir)):
            t0 = time.time()
            snapshot_download(REPO, local_dir=a.dir, allow_patterns=["*.safetensors", "*.json"])
            print(f"downloaded in {time.time() - t0:.0f}s", flush=True)
        cfg = AutoConfig.from_pretrained(a.dir)
        tok = AutoTokenizer.from_pretrained(a.dir)
        ids = tok(open(a.text).read(), add_special_tokens=True)["input_ids"][:a.tokens]
        decode, eos = tok.decode, tok.eos_token_id
    n = len(ids)
    out_path = a.report or os.path.join(a.dir, "report.json")
    base_file = out_path + ".resident_logits.pt"
    second = a.phase == "concurrent"
    report = json.load(open(out_path)) if second else {"schema": accept.SCHEMA, "provenance": provenance(), "tokens": n, "text": None if smoke else os.path.abspath(a.text), "smoke": smoke, "triton_f32_default": os.environ.get("TRITON_F32_DEFAULT"),
              "repeats": a.repeats, "slots": a.slots, "backends": a.backends, "runs": [], "concurrent": [], "layouts": {}}
    adapter = bamba_stepping(cfg)
    tgt = torch.tensor(ids[1:])
    if a.phase == "base":
        return base_phase(a, cfg, ids, adapter, out_path, base_file)
    if second:
        import sys
        from paramplane import Manifest
        report.update(concurrent=[], backends=a.backends, slots_concurrent=a.slots)
        for k in ("skipped", "out_of_memory", "capacity", "rejected"):
            report.pop(k, None)
        if not (os.path.exists(base_file) and os.path.exists(out_path + ".manifest.json") and os.path.exists(out_path + ".worker_bytes.json")):
            argv = [x for i, x in enumerate(sys.argv) if x != "--phase" and (i == 0 or sys.argv[i - 1] != "--phase")]
            subprocess.check_call([sys.executable] + argv + ["--phase", "base"])          # a separate process: it ends, and its GPU memory with it
        manifest = Manifest.from_json(open(out_path + ".manifest.json").read())
        ref = torch.load(out_path + ".reference_logits.pt") if os.path.exists(out_path + ".reference_logits.pt") else None
        report["worker_measurement"] = json.load(open(out_path + ".worker_bytes.json"))
    else:
        manifest, ref = first_phase(a, cfg, ids, n, tgt, adapter, report, out_path, base_file, smoke, decode, eos)
    dev = a.devices[0]
    endpoint = a.endpoint or os.path.join(a.dir, "ep")
    counts = [k for k in (2, 4) if len(a.devices) >= k] if not smoke else [2]

    def sharded(k, layout, delivery, backend="peer"):
        devs = a.devices[:k] if not smoke else [dev] * k
        return Placement.sharded_stream(devs, backend=backend, slots=a.slots, layout=layout, delivery=delivery, allow_shared_device=smoke, **({"min_shard_bytes": 4096} if smoke else {}))

    second_phase(a, cfg, ids, n, adapter, manifest, ref, report, out_path, base_file, smoke, dev, endpoint, counts, sharded)


def first_phase(a, cfg, ids, n, tgt, adapter, report, out_path, base_file, smoke, decode, eos):
    """The reference forward and every placement with one worker, in this process (placements are compared bit for bit, which only
    one process can promise). Ends by replacing this process with the concurrent phase."""
    from transformers import AutoModelForCausalLM
    t0 = time.time()
    ref_devs = a.reference_device.split(",")                          # "cuda:6,cuda:7": the fp32 model does not fit one GPU, so it is split over two
    ref_model = AutoModelForCausalLM.from_pretrained(a.dir, dtype=torch.float32).eval()
    if len(ref_devs) == 2:
        ref_model = split_reference(ref_model, torch.device(ref_devs[0]), torch.device(ref_devs[1]))
    else:
        ref_model = ref_model.to(ref_devs[0])
    report["reference_path"] = f"library fp32 forward on {' and '.join(ref_devs)}" + (" (layers split between them)" if len(ref_devs) == 2 else "")
    before_dev = torch.cuda.current_device()
    with torch.no_grad(), torch.cuda.device(ref_devs[0]):               # the library's Triton scan runs on the current CUDA device
        first = ref_model(torch.tensor(ids, device=ref_devs[0])[None], use_cache=False).logits[0].float().cpu()
        ref = ref_model(torch.tensor(ids, device=ref_devs[0])[None], use_cache=False).logits[0].float().cpu()       # the second call is the reference: the first one includes kernel autotuning
    torch.cuda.set_device(before_dev)
    del ref_model
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    report["reference"] = {"loss": float(F.cross_entropy(ref[:-1], tgt)), "seconds": time.time() - t0, "first_call_max_abs_diff_to_second": float((first - ref).abs().max())}
    print("reference:", report["reference"], flush=True)

    t0 = time.time()
    manifest = build_manifest(checkpoint_source(a.dir), units=adapter.units, meta={"repo": REPO if not smoke else "random-smoke", "adapter": adapter.id})
    dtypes = {}
    for s in manifest.tensors.values():
        dtypes[s.dtype] = dtypes.get(s.dtype, 0) + s.nbytes
    report["manifest"] = {"identity": manifest.identity, "seconds": time.time() - t0, "bytes": manifest.total_bytes, "bytes_by_dtype": dtypes, "tensors": len(manifest.tensors),
                          "aliases": len(manifest.aliases), "units": len(manifest.units), "largest_unit_bytes": manifest.max_unit_bytes()}
    print("manifest:", report["manifest"], flush=True)

    dev = a.devices[0]
    endpoint = a.endpoint or os.path.join(a.dir, "ep")
    counts = [k for k in (2, 4) if len(a.devices) >= k] if not smoke else [2]

    def sharded(k, layout, delivery, backend="peer"):
        devs = a.devices[:k] if not smoke else [dev] * k
        return Placement.sharded_stream(devs, backend=backend, slots=a.slots, layout=layout, delivery=delivery, allow_shared_device=smoke, **({"min_shard_bytes": 4096} if smoke else {}))

    plans = [("shared_resident", Placement.shared_resident(dev), None, None, None, (1,))]
    plans += [(f"sharded_stream x{k}", sharded(k, layout, delivery, bk), layout, delivery, bk, (0, 1)) for bk in a.backends for k in counts for layout, delivery in VARIANTS]
    base = None
    # ---- one worker, every placement
    for name, placement, layout, delivery, backend, depths in plans:
        t0 = time.time()
        with Service.from_checkpoint(a.dir, placement, manifest=manifest).start(endpoint) as svc:
            load = time.time() - t0
            if layout:
                report["layouts"][f"{name} {layout}"] = svc.plan.layout
            for depth in depths:
                with Client.connect(endpoint, device=dev, expected_checkpoint=manifest.identity) as c:
                    model = c.wrap(adapter, execution="fp32_reference", prefetch_depth=depth)
                    torch.cuda.reset_peak_memory_stats(dev)
                    model.stepper().consume(ids[:128], "all")                                  # warm-up (kernel compilation)
                    torch.cuda.synchronize(dev)
                    c.stats.update(device_syncs=0, ready_pending=0)
                    before = status(endpoint, reset=True)["owners"]                           # the owners' window: the timed passes and the generation
                    secs = []
                    for _ in range(a.repeats):
                        t1 = time.time()
                        lg = model.stepper().consume(ids, "all")
                        torch.cuda.synchronize(dev)                                            # the measurement's own boundary, not the package's
                        secs.append(time.time() - t1)
                    syncs, pending = c.stats["device_syncs"], c.stats["ready_pending"]
                    lg = lg.cpu()
                    gen = model.generate(ids[:min(512, n)], eos=eos, max_new=24)
                    d = (lg - ref).abs()
                    run = {"placement": name, "layout": layout, "delivery": delivery, "transport": backend, "prefetch_depth": depth, "workers_per_device": 1, "schedule": "aligned", "load_seconds": load,
                           "ms_per_token": 1e3 * statistics.mean(secs) / n, "ms_per_token_stdev": 1e3 * (statistics.stdev(secs) if len(secs) > 1 else 0.0) / n,
                           "loss": float(F.cross_entropy(lg[:-1], tgt)), "max_abs_dlogit_vs_reference": float(d.max()),
                           "argmax_agreement": float((lg.argmax(-1) == ref.argmax(-1)).float().mean()), "worker_peak_bytes": torch.cuda.max_memory_allocated(dev),
                           "worker_reserved_bytes": torch.cuda.max_memory_reserved(dev),
                           "worker_process_bytes": process_gpu_bytes(dev) if base is None else None,      # of this process after its first configuration only: later ones add to it
                           "worker_device_syncs": syncs, "ready_pending": pending, "generated": decode(gen["ids"]), "resident_mapping_intact": c.verify() if not c.streaming else None}
                    if base is None:
                        base = (lg, gen["ids"])
                        torch.save(lg, base_file)
                        if a.save:
                            torch.save({"reference": ref, "stepping": lg, "ids": ids}, a.save)
                    run["identical_to_resident"] = bool(torch.equal(lg, base[0])) and gen["ids"] == base[1]
                    run["max_abs_dlogit_vs_resident"] = float((lg - base[0]).abs().max())
                run.update(owner_view(endpoint, before))
                report["runs"].append(run)
                print(json.dumps({k: v for k, v in run.items() if k not in ("owners", "generated")}), flush=True)
                json.dump(report, open(out_path, "w"), indent=1)
    open(out_path + ".manifest.json", "w").write(manifest.to_json())
    torch.save(ref, out_path + ".reference_logits.pt")
    json.dump(report, open(out_path, "w"), indent=1)
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(sys.executable, [sys.executable] + sys.argv + ["--phase", "concurrent"])     # a fresh process image: nothing of this phase stays on a GPU


def second_phase(a, cfg, ids, n, adapter, manifest, ref, report, out_path, base_file, smoke, dev, endpoint, counts, sharded):
    """Concurrent workers (separate processes), the optional research-forward comparison, acceptance."""
    tok_dir = a.dir
    # ---- concurrent workers (separate processes)
    if not a.no_concurrent:
        W_bytes = manifest.total_bytes
        CTX = 500 << 20                                              # a process's CUDA context on a device (measured: 0.4 to 0.45 GiB)
        OWN = 3 * CTX                                                # an owner beyond its bytes: context and allocator slack (measured 1.4 GiB for the resident owner)
        free = torch.cuda.mem_get_info(dev)[0]
        measured = [report.get("worker_measurement", {}).get("worker_process_bytes")]
        measured = [m for m in measured if m]
        # what a worker really takes from the device: the whole process (allocator reservation, context, kernels' own allocations)
        peak = (measured[0] if measured else max(r["worker_reserved_bytes"] for r in report["runs"]) + CTX) + (256 << 20)
        report["capacity"] = {"device_free_bytes": free, "worker_bytes": peak, "worker_bytes_source": "nvidia-smi: a fresh single-worker process on its own GPU, plus 256 MiB" if measured else "allocator reservation plus a context",
                              "checkpoint_bytes": W_bytes, "rule": "a configuration runs when its estimate is below 96 % of the free memory; otherwise it is listed under skipped. "
                              "A configuration that still runs out of memory is recorded under out_of_memory and the run continues"}
        fits = lambda need: need < 0.96 * free

        def attempt(label, plan, on_start=None):
            """Run concurrent workers; an out-of-memory failure is a measured capacity result, not the end of the benchmark."""
            try:
                return run_concurrent(plan, a.dir, ids, a.worker_timeout, on_start)
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                report.setdefault("out_of_memory", []).append(f"{label}: {str(e)[:160]}")
                print(json.dumps({"out_of_memory": label}), flush=True)
                return None, None
        block = 64
        cfgc = {"layout": None, "delivery": None, "transport": None, "prefetch_depth": 1, "schedule": "aligned", "idle_owners": 0}

        def worker(i, blk=block):
            return {"index": i, "block": blk, "depth": 1, "passes": a.repeats, "base": base_file}

        def stagger(i):
            return (64, 48, 96, 32)[i % 4]                           # different block sizes: different rates, different units at any moment

        for W in sorted(set(a.workers)):
            # W private copies on one GPU: W cohorts, one worker each
            if fits(W * (W_bytes + OWN + peak)):
                svcs, eps = [], [f"{endpoint}p{i}" for i in range(W)]
                try:
                    for ep in eps:
                        svcs.append(Service.from_checkpoint(a.dir, Placement.shared_resident(dev), manifest=manifest).start(ep))
                    res, mem = attempt(f"private_copies x{W}", [(ep, dev, worker(i)) for i, ep in enumerate(eps)])
                    if res is not None:
                        views = [owner_view(ep) for ep in eps]
                        report["concurrent"].append(concurrent_summary("private_copies", {**cfgc, "workers_per_device": W}, res, mem,
                                                                       {"owners": [o for v in views for o in v["owners"]], "quarantined_slots": 0, "owner_allocation_growth": []}))
                        print(json.dumps({k: v for k, v in report["concurrent"][-1].items() if k not in ("gpu_used_bytes", "owners")}), flush=True)
                finally:
                    for s in svcs:
                        s.stop(force=True)
            else:
                report.setdefault("skipped", []).append(f"private_copies x{W}: {W} copies and workers need about {W * (W_bytes + OWN + peak) / 2 ** 30:.1f} GiB, {free / 2 ** 30:.1f} GiB are free on {dev}")
            if fits(W_bytes + OWN + W * peak):
                with Service.from_checkpoint(a.dir, Placement.shared_resident(dev), manifest=manifest).start(endpoint):
                    win = {}
                    res, mem = attempt(f"shared_resident x{W}", [(endpoint, dev, worker(i)) for i in range(W)], lambda: win.update(b=status(endpoint, reset=True)["owners"]))
                    if res is not None:
                        report["concurrent"].append(concurrent_summary("shared_resident", {**cfgc, "workers_per_device": W}, res, mem, owner_view(endpoint, win["b"])))
                        print(json.dumps({k: v for k, v in report["concurrent"][-1].items() if k not in ("gpu_used_bytes", "owners")}), flush=True)
            else:
                report.setdefault("skipped", []).append(f"shared_resident x{W}: one copy and {W} workers need about {(W_bytes + OWN + W * peak) / 2 ** 30:.1f} GiB, {free / 2 ** 30:.1f} GiB are free on {dev}")
            json.dump(report, open(out_path, "w"), indent=1)
        k = counts[-1]
        devs = a.devices[:k] if not smoke else [dev]
        for layout, delivery, backend in [(*VARIANTS[0], bk) for bk in a.backends] + [(*VARIANTS[-1], "peer")]:     # the new path on each transfer backend, and the first version's
            pl = sharded(k, layout, delivery, backend)
            fixed = max(pl.build_layout(manifest).owner_bytes) + a.slots * manifest.max_unit_bytes() + OWN + CTX * (len(pl.devices) - 1)     # shard, slot pool, the owner, and a context of every other owner
            with Service.from_checkpoint(a.dir, pl, manifest=manifest).start(endpoint):
                name = f"sharded_stream x{k}"
                for W in sorted(set(a.workers)):
                    if W > a.slots:
                        continue
                    if not fits(fixed + W * peak) and fixed + W * peak < a.attempt_within * free:
                        report.setdefault("attempted_beyond_estimate", []).append(f"{name} {layout}/{delivery} [{backend}] x{W}: estimate {(fixed + W * peak) / 2 ** 30:.1f} GiB, {free / 2 ** 30:.1f} GiB free")
                    elif not fits(fixed + W * peak):
                        report.setdefault("skipped", []).append(f"{name} {layout}/{delivery} [{backend}] x{W}: a shard, the slot pool and {W} workers need about {(fixed + W * peak) / 2 ** 30:.1f} GiB, {free / 2 ** 30:.1f} GiB are free")
                        continue
                    for schedule in ("aligned", "staggered"):
                        if schedule == "staggered" and W * len(devs) == 1:
                            continue
                        win = {}
                        plan = [(endpoint, d, worker(i, block if schedule == "aligned" else stagger(i + j))) for j, d in enumerate(devs) for i in range(W)]
                        res, mem = attempt(f"{name} {layout}/{delivery} [{backend}] x{W} {schedule}", plan, lambda: win.update(b=status(endpoint, reset=True)["owners"]))
                        if res is None:
                            break
                        report["concurrent"].append(concurrent_summary(name, {**cfgc, "layout": layout, "delivery": delivery, "transport": backend, "workers_per_device": W, "schedule": schedule},
                                                                       res, mem, owner_view(endpoint, win["b"])))
                        print(json.dumps({kk: v for kk, v in report["concurrent"][-1].items() if kk not in ("gpu_used_bytes", "owners")}), flush=True)
                if not smoke and k > 1:                              # workers on the first device only: the other owners are idle sources
                    W = max([w for w in sorted(set(a.workers)) if w <= a.slots and fits(fixed + w * peak)] or [1])
                    win = {}
                    res, mem = attempt(f"{name} {layout}/{delivery} [{backend}] x{W} idle sources", [(endpoint, dev, worker(i, stagger(i))) for i in range(W)], lambda: win.update(b=status(endpoint, reset=True)["owners"]))
                    if res is not None:
                        report["concurrent"].append(concurrent_summary(name, {**cfgc, "layout": layout, "delivery": delivery, "transport": backend, "workers_per_device": W, "schedule": "staggered", "idle_owners": k - 1},
                                                                       res, mem, owner_view(endpoint, win["b"])))
                        print(json.dumps({kk: v for kk, v in report["concurrent"][-1].items() if kk not in ("gpu_used_bytes", "owners")}), flush=True)
            json.dump(report, open(out_path, "w"), indent=1)
    if a.research_forward:                                           # the forward this adapter was ported from, on its own private copy of the weights
        import sys
        os.environ["HYSERVE"] = "off"
        sys.path.insert(0, a.research_forward)
        import hyb
        hyb.MODELS["bamba-9b-v2"]["repo"] = a.dir
        w, _ = hyb.load("bamba-9b-v2")
        hy = hyb.Hybrid(w)
        report["research_forward"] = {"hyb_sha256": __import__("hashlib").sha256(open(os.path.join(a.research_forward, "hyb.py"), "rb").read()).hexdigest(), "blocks": {}}
        with Service.from_checkpoint(a.dir, Placement.shared_resident(dev), manifest=manifest).start(endpoint), Client.connect(endpoint, device=dev) as c:
            model = c.wrap(adapter, execution="fp32_reference")
            for blk in (64, 256, n):
                with torch.no_grad(), torch.cuda.device(dev):
                    old = hyb.Stepper(hy, blk).consume(ids, "all").cpu()
                new = model.stepper(block=blk).consume(ids, "all").cpu()
                report["research_forward"]["blocks"][str(blk)] = {"identical": bool(torch.equal(old, new)), "max_abs_diff": float((old - new).abs().max()), "max_abs_dlogit_vs_reference": float((old - ref).abs().max())}
        print("research forward:", report["research_forward"], flush=True)
    for f in (base_file, out_path + ".manifest.json", out_path + ".reference_logits.pt", out_path + ".worker_bytes.json"):
        if os.path.exists(f):
            os.remove(f)
    report["rejected"] = accept.bamba(report, expect_research=bool(a.research_forward), n_devices=len(a.devices) if not smoke else None)
    json.dump(report, open(out_path, "w"), indent=1)
    print(json.dumps({"runs": len(report["runs"]), "concurrent": len(report["concurrent"]), "skipped": report.get("skipped"), "out_of_memory": report.get("out_of_memory"), "rejected": report["rejected"]}))
    if report["rejected"]:                                           # a finished benchmark with a wrong result is a failed benchmark
        raise SystemExit("NOT accepted: " + "; ".join(report["rejected"]))


if __name__ == "__main__":
    main()
