"""A real checkpoint through the package: Bamba-9B-v2 (transformers BambaForCausalLM), stepping adapter, fp32_reference execution.

    python benchmarks/bamba_real.py --dir /data/bamba --devices cuda:0 cuda:1 cuda:2 cuda:3 --reference-device cuda:7

Downloads the checkpoint if `--dir` has none. Then: (1) the checkpoint's own fp32 forward on a text, once, as the reference; (2) the
stepping adapter on weights served resident and sharded over 2 and 4 GPUs, with and without prefetch: agreement with the reference,
equality between placements (same process, same device: expected bit for bit), time per token, worker memory.

Measured on 8 x H200 (2026-11-28): the adapter's logits are the same in every placement and equal to the research forward it was
ported from; against the library's forward they differ by at most 6e-4 with TRITON_F32_DEFAULT=ieee and by 0.065 without it (the
library's kernels then use approximate fp32 operations; the adapter's result does not change).
"""
import argparse
import json
import os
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1", "cuda:2", "cuda:3"])
    ap.add_argument("--reference-device", default="cuda:7")
    ap.add_argument("--tokens", type=int, default=1536)
    ap.add_argument("--text", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "DESIGN.md"))
    ap.add_argument("--report", default=None, help="where to write the report (default: <dir>/report.json)")
    ap.add_argument("--save", default=None, help="save the reference and resident logits to this file")
    ap.add_argument("--research-forward", default=None, help="directory holding the research harness's hyb.py: also compare with its Stepper on a private copy (block sizes 64, 256, all)")
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    if not os.path.isdir(a.dir) or not any(f.endswith(".safetensors") for f in os.listdir(a.dir)):
        t0 = time.time()
        snapshot_download(REPO, local_dir=a.dir, allow_patterns=["*.safetensors", "*.json"])
        print(f"downloaded in {time.time() - t0:.0f}s", flush=True)
    cfg = AutoConfig.from_pretrained(a.dir)
    tok = AutoTokenizer.from_pretrained(a.dir)
    ids = tok(open(a.text).read(), add_special_tokens=True)["input_ids"][:a.tokens]
    n = len(ids)
    report = {"provenance": provenance(), "tokens": n, "text": os.path.abspath(a.text), "triton_f32_default": os.environ.get("TRITON_F32_DEFAULT"), "runs": []}

    t0 = time.time()
    ref_model = AutoModelForCausalLM.from_pretrained(a.dir, dtype=torch.float32).to(a.reference_device).eval()
    with torch.no_grad(), torch.cuda.device(a.reference_device):          # the library's Triton scan runs on the current CUDA device
        first = ref_model(torch.tensor(ids, device=a.reference_device)[None]).logits[0].float().cpu()
        ref = ref_model(torch.tensor(ids, device=a.reference_device)[None]).logits[0].float().cpu()       # the second call is the reference: the first one includes kernel autotuning
    del ref_model
    torch.cuda.empty_cache()
    tgt = torch.tensor(ids[1:])
    report["reference"] = {"loss": float(F.cross_entropy(ref[:-1], tgt)), "seconds": time.time() - t0, "first_call_max_abs_diff_to_second": float((first - ref).abs().max())}
    print("reference:", report["reference"], flush=True)

    adapter = bamba_stepping(cfg)
    t0 = time.time()
    manifest = build_manifest(checkpoint_source(a.dir), units=adapter.units, meta={"repo": REPO, "adapter": adapter.id})
    dtypes = {}
    for s in manifest.tensors.values():
        dtypes[s.dtype] = dtypes.get(s.dtype, 0) + s.nbytes
    report["manifest"] = {"identity": manifest.identity, "seconds": time.time() - t0, "bytes": manifest.total_bytes, "bytes_by_dtype": dtypes, "tensors": len(manifest.tensors),
                          "aliases": len(manifest.aliases), "units": len(manifest.units), "largest_unit_bytes": manifest.max_unit_bytes()}
    print("manifest:", report["manifest"], flush=True)

    dev = a.devices[0]
    plans = [("shared_resident", Placement.shared_resident(dev), (1,))]
    for k in (2, 4):
        if len(a.devices) >= k:
            plans.append((f"sharded_stream x{k}", Placement.sharded_stream(a.devices[:k], slots=2), (0, 1)))
    endpoint = os.path.join(a.dir, "ep")
    base = None
    for name, placement, depths in plans:
        t0 = time.time()
        with Service.from_checkpoint(a.dir, placement, manifest=manifest).start(endpoint) as svc:
            load = time.time() - t0
            for depth in depths:
                with Client.connect(endpoint, device=dev, expected_checkpoint=manifest.identity) as c:
                    model = c.wrap(adapter, execution="fp32_reference", prefetch_depth=depth)
                    torch.cuda.reset_peak_memory_stats(dev)
                    model.stepper().consume(ids[:128], "all")                                  # warm-up (kernel compilation)
                    torch.cuda.synchronize(dev)
                    t1 = time.time()
                    lg = model.stepper().consume(ids, "all")
                    torch.cuda.synchronize(dev)
                    sec = time.time() - t1
                    lg = lg.cpu()
                    gen = model.generate(ids[:512], eos=tok.eos_token_id, max_new=24)
                    d = (lg - ref).abs()
                    run = {"placement": name, "prefetch_depth": depth, "load_seconds": load, "ms_per_token": 1e3 * sec / n, "loss": float(F.cross_entropy(lg[:-1], tgt)),
                           "max_abs_dlogit_vs_reference": float(d.max()), "argmax_agreement": float((lg.argmax(-1) == ref.argmax(-1)).float().mean()),
                           "worker_peak_bytes": torch.cuda.max_memory_allocated(dev), "generated": tok.decode(gen["ids"]), "resident_mapping_intact": c.verify() if not c.streaming else None}
                    if base is None:
                        base = (lg, gen["ids"])
                        if a.save:
                            torch.save({"reference": ref, "stepping": lg, "ids": ids}, a.save)
                    run["identical_to_resident"] = bool(torch.equal(lg, base[0])) and gen["ids"] == base[1]
                    run["max_abs_dlogit_vs_resident"] = float((lg - base[0]).abs().max())
                owners = status(endpoint, verify=True)["owners"]
                run["owners"] = [{"device": o["device"], "source_GiB": o["source_bytes"] / 2 ** 30, "intact": o["verify"]["intact"], "peer_GiB": o["peer_bytes"] / 2 ** 30,
                                  "fills": o.get("pool", {}).get("fills", 0), "prefetch_used": o.get("pool", {}).get("prefetch_used", 0)} for o in owners]
                report["runs"].append(run)
                print(json.dumps(run), flush=True)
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
    report["rejected"] = accept.bamba(report, expect_research=bool(a.research_forward), n_devices=len(a.devices))
    json.dump(report, open(a.report or os.path.join(a.dir, "report.json"), "w"), indent=1)
    if report["rejected"]:                                           # a finished benchmark with a wrong result is a failed benchmark
        raise SystemExit("NOT accepted: " + "; ".join(report["rejected"]))


if __name__ == "__main__":
    main()
