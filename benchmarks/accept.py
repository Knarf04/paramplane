"""Acceptance rules for the benchmark reports. A benchmark that finishes is not thereby correct: these checks decide, and both the
benchmark scripts and validate.sh fail when one does not hold. The thresholds are declared here, before any run they judge:

  synthetic   every materialized tensor carries the manifest's checksum (bad_tensors == 0), every owner's bytes are intact, the scalar
              output fingerprint agrees across devices and placements, and the expected placements are all present
  bamba       every placement is identical to resident (logits and generated tokens), owners intact; against the library's own fp32
              forward the largest logit difference is at most MAX_REFERENCE_DLOGIT and the top token agrees at MIN_ARGMAX_AGREEMENT of
              the positions (the thresholds the research harness has used for this comparison since its first validation); when the
              research forward was requested, it is identical at every block size
"""
from __future__ import annotations

import json
import sys

MAX_REFERENCE_DLOGIT = 5e-2
MIN_ARGMAX_AGREEMENT = 0.995


def synthetic(report: dict, n_devices: int | None = None) -> list[str]:
    bad = []
    runs = report.get("runs", [])
    if not runs:
        bad.append("no run in the report")
    for r in runs:
        tag = f"{r.get('placement')} depth {r.get('prefetch_depth')}"
        if r.get("bad_tensors") != 0:
            bad.append(f"{tag}: {r.get('bad_tensors')} materialized tensors differ from the manifest")
        if r.get("owners_intact") is not True:
            bad.append(f"{tag}: an owner's bytes changed")
        if r.get("same_fingerprint_on_every_device") is not True:
            bad.append(f"{tag}: the output fingerprint differs between devices")
    if report.get("same_fingerprint_in_every_placement") is not True:
        bad.append("the output fingerprint differs between placements")
    have = {(r.get("placement"), r.get("prefetch_depth")) for r in runs}
    want = {("shared_resident", 0)}
    if n_devices and n_devices > 1:
        want |= {("replicated", 0)} | {(f"sharded_stream x{n}", d) for n in {2, 4, n_devices} if n <= n_devices for d in (0, 1)}
    if want - have:
        bad.append(f"missing configurations: {sorted(want - have)}")
    return bad


def bamba(report: dict, expect_research: bool = False, n_devices: int | None = None) -> list[str]:
    bad = []
    runs = report.get("runs", [])
    if not runs:
        bad.append("no run in the report")
    for r in runs:
        tag = f"{r.get('placement')} depth {r.get('prefetch_depth')}"
        if r.get("identical_to_resident") is not True:
            bad.append(f"{tag}: logits or generated tokens differ from resident (max |d| {r.get('max_abs_dlogit_vs_resident')})")
        if not all(o.get("intact") is True for o in r.get("owners", [{}])):
            bad.append(f"{tag}: an owner's bytes changed")
        if not (r.get("max_abs_dlogit_vs_reference", 1e9) <= MAX_REFERENCE_DLOGIT):
            bad.append(f"{tag}: {r.get('max_abs_dlogit_vs_reference')} from the library forward exceeds {MAX_REFERENCE_DLOGIT}")
        if not (r.get("argmax_agreement", 0.0) >= MIN_ARGMAX_AGREEMENT):
            bad.append(f"{tag}: top-token agreement {r.get('argmax_agreement')} is below {MIN_ARGMAX_AGREEMENT}")
    have = {(r.get("placement"), r.get("prefetch_depth")) for r in runs}
    want = {("shared_resident", 1)} | {(f"sharded_stream x{n}", d) for n in (2, 4) if n_devices is None or n <= n_devices for d in (0, 1)}
    if n_devices is not None and want - have:
        bad.append(f"missing configurations: {sorted(want - have)}")
    if expect_research:
        blocks = report.get("research_forward", {}).get("blocks", {})
        if len(blocks) < 3:
            bad.append("the research-forward comparison is missing")
        for blk, v in blocks.items():
            if v.get("identical") is not True:
                bad.append(f"research forward, block {blk}: not identical (max |d| {v.get('max_abs_diff')})")
    return bad


def main(argv=None) -> int:
    """accept.py synthetic|bamba REPORT [--devices N] [--research]"""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("synthetic", "bamba"))
    ap.add_argument("report")
    ap.add_argument("--devices", type=int, default=None)
    ap.add_argument("--research", action="store_true")
    a = ap.parse_args(argv)
    rep = json.load(open(a.report))
    bad = synthetic(rep, a.devices) if a.kind == "synthetic" else bamba(rep, a.research, a.devices)
    for b in bad:
        print("REJECTED:", b)
    print(f"{a.kind}: {'accepted' if not bad else 'NOT accepted'} ({len(rep.get('runs', []))} configurations)")
    return 0 if not bad else 3


if __name__ == "__main__":
    sys.exit(main())
