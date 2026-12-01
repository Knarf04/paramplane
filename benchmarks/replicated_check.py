"""Why do resident workers on four GPUs at once not all run at the single-GPU speed? Replicated placement, no transfers at all:
each GPU's worker alone, then pairs, then all four aligned, with the workers' CPU affinity and the GPUs' state sampled."""
import argparse, json, os, subprocess, sys
os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")
import bamba_real as br
from paramplane import Manifest, Placement, Service, status

def smi():
    q = "index,temperature.gpu,power.draw,utilization.gpu,clocks.current.graphics,clocks_throttle_reasons.active"
    try:
        return subprocess.check_output(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], timeout=30).decode().strip().replace("\n", " | ")
    except Exception as e:
        return repr(e)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--out", required=True); ap.add_argument("--endpoint", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    text = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "DESIGN.md")
    ids = AutoTokenizer.from_pretrained(a.dir)(open(text).read(), add_special_tokens=True)["input_ids"][:1536]
    manifest = Manifest.from_json(open(os.path.join(a.out, "manifest.json")).read())
    base = os.path.join(a.out, "resident_logits.pt")
    devs = [f"cuda:{i}" for i in range(4)]
    print("affinity of this process:", len(os.sched_getaffinity(0)), "cpus:", sorted(os.sched_getaffinity(0))[:4], "...", sorted(os.sched_getaffinity(0))[-4:], flush=True)
    print("idle:", smi(), flush=True)
    out = []
    with Service.from_checkpoint(a.dir, Placement.replicated(devs), manifest=manifest).start(a.endpoint):
        for name, group in [(f"alone {d}", [d]) for d in devs] + [("pair 0+1", devs[:2]), ("pair 2+3", devs[2:]), ("pair 0+2", [devs[0], devs[2]]), ("all four", devs), ("all four again", devs)]:
            seen = {}
            res, mem = br.run_concurrent([(a.endpoint, d, {"index": 0, "block": 64, "depth": 1, "passes": 3, "base": base}) for d in group], a.dir, ids, 1800.0, lambda: seen.update(s=smi()))
            rates = {dev: round(r["tokens"] / (sum(r["passes"]) / len(r["passes"]))) for (dev, _, _), r in res.items()}
            out.append({"case": name, "tokens_per_second": rates, "gpus_at_start": seen.get("s"), "gpus_at_end": smi()})
            print(f"{name:16s} {dict(sorted(rates.items()))}   at end: {out[-1]['gpus_at_end']}", flush=True)
    json.dump(out, open(os.path.join(a.out, "replicated_check.json"), "w"), indent=1)
