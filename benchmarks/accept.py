"""Acceptance rules for the benchmark reports. A benchmark that finishes is not thereby correct: these checks decide, and both the
benchmark scripts and validate.sh fail when one does not hold. The thresholds are declared here, before any run they judge. They
are correctness and contract gates only: no rule requires a speed-up, and a slower configuration is reported, not rejected.
Saved reports of the first version (no "schema" field) are judged by that version's rules, unchanged below.

  synthetic   every materialized tensor carries the manifest's checksum (bad_tensors == 0); every owner's bytes are intact; the scalar
              output fingerprint agrees between aligned workers and between placements; every worker completed its units; no slot
              was quarantined; no owner's allocations grew during a run (bounded memory); with event delivery neither the workers
              nor the owners synchronized a device on the request path; the expected configurations are all present
  bamba       every placement is identical to resident (logits and generated tokens), owners intact; against the library's own fp32
              forward the largest logit difference is at most MAX_REFERENCE_DLOGIT and the top token agrees at MIN_ARGMAX_AGREEMENT of
              the positions (the thresholds the research harness has used for this comparison since its first validation); when the
              research forward was requested, it is identical at every block size; concurrent workers (separate processes) produce
              the resident logits within MAX_CROSS_PROCESS_DLOGIT with the same top tokens, complete equal work, leave no quarantined
              slot and no grown owner allocation; event delivery ran without device-wide synchronization on the request path
"""
from __future__ import annotations

import json
import sys

MAX_REFERENCE_DLOGIT = 5e-2
MIN_ARGMAX_AGREEMENT = 0.995
MAX_CROSS_PROCESS_DLOGIT = 1e-3     # separate processes on identical weights differ at the 1e-7 level in a matrix product; a whole forward stays far below this
VARIANTS = [("param", "event"), ("flat", "event"), ("param", "sync"), ("flat", "sync")]
SCHEMA = 2                          # reports of this version say "schema": 2; reports without it are judged by the first version's rules


def _tag(r: dict) -> str:
    extra = f" {r.get('layout')}/{r.get('delivery')}" if r.get("layout") else ""
    extra += f" [{r.get('transport')}]" if r.get("transport") not in (None, "peer") else ""
    return (f"{r.get('placement')}{extra} depth {r.get('prefetch_depth')} x{r.get('workers_per_device', 1)} {r.get('schedule', 'aligned')}"
            + (f" idle {r.get('idle_owners')}" if r.get("idle_owners") else ""))


def synthetic(report: dict, n_devices: int | None = None) -> list[str]:
    if report.get("schema", 1) < SCHEMA:                             # a report of the first version (flat layout, synchronous delivery only)
        return _synthetic_v1(report, n_devices)
    bad = []
    runs = report.get("runs", [])
    if not runs:
        bad.append("no run in the report")
    for r in runs:
        tag = _tag(r)
        if r.get("bad_tensors") != 0:
            bad.append(f"{tag}: {r.get('bad_tensors')} materialized tensors differ from the manifest")
        if r.get("owners_intact", True) is not True:
            bad.append(f"{tag}: an owner's bytes changed")
        if r.get("fingerprints_agree") is not True:
            bad.append(f"{tag}: the output fingerprint differs between aligned workers")
        if len(set(r.get("units_completed", [0]))) != 1 or not all(r.get("units_completed", [0])):
            bad.append(f"{tag}: workers completed different numbers of units ({r.get('units_completed')})")
        if r.get("quarantined_slots", 0):
            bad.append(f"{tag}: {r.get('quarantined_slots')} slots were quarantined")
        if any(g != 0 for g in r.get("owner_allocation_growth", [])):
            bad.append(f"{tag}: an owner's allocations grew during the run ({r.get('owner_allocation_growth')})")
        if r.get("delivery") == "event" and (r.get("worker_device_syncs", 0) or r.get("owner_device_syncs", 0)):
            bad.append(f"{tag}: device-wide synchronization on the event path (workers {r.get('worker_device_syncs')}, owners {r.get('owner_device_syncs')})")
    if report.get("same_fingerprint_in_every_placement") is not True:
        bad.append("the output fingerprint differs between placements")
    have = {(r.get("placement"), r.get("layout"), r.get("delivery"), r.get("prefetch_depth"), r.get("transport") or None) for r in runs}
    want = {("shared_resident", None, None, 0, None), ("private_copies", None, None, 0, None)}
    if n_devices and n_devices > 1:                                  # every transfer backend the run declared must be complete
        want |= {("replicated", None, None, 0, None)} | {(f"sharded_stream x{n}", lay, d, depth, bk) for bk in report.get("backends", ["peer"])
                                                         for n in {2, 4, n_devices} if n <= n_devices for lay, d in VARIANTS for depth in (0, 1)}
    have |= {(p, lay, d, depth, "peer") for p, lay, d, depth, bk in have if bk is None and lay is not None}      # reports written before the field existed
    if want - have:
        bad.append(f"missing configurations: {sorted(want - have, key=str)}")
    return bad


def comparisons(report: dict) -> list[dict]:
    """The like-for-like comparisons of DESIGN.md §17.6, each between two runs that differ in one thing. ratio > 1: the first is
    faster. Reported as measured; nothing here is an acceptance threshold."""
    runs = report.get("runs", [])

    def find(transport="peer", **want):
        for r in runs:
            if all(r.get(k) == v for k, v in want.items()) and (r.get("transport") or "peer") == (transport if r.get("layout") else "peer"):
                return r
        return None

    def pair(what, a, b):
        if a is None or b is None:
            return None
        return {"comparison": what, "first": _tag(a), "second": _tag(b), "first_products_per_second": a["products_per_second"], "first_stdev": a["products_per_second_stdev"],
                "second_products_per_second": b["products_per_second"], "second_stdev": b["products_per_second_stdev"],
                "ratio_first_over_second": a["products_per_second"] / b["products_per_second"] if b["products_per_second"] else None,
                "first_wait_p99": a.get("wait_p99"), "second_wait_p99": b.get("wait_p99")}

    out = []
    base = dict(schedule="aligned", idle_owners=0)
    for W in sorted({r.get("workers_per_device", 1) for r in runs}):
        out.append(pair(f"shared resident vs private copies, {W} workers on one GPU", find(placement="shared_resident", workers_per_device=W), find(placement="private_copies", workers_per_device=W)))
    for name in sorted({r["placement"] for r in runs if str(r.get("placement", "")).startswith("sharded_stream")}):
        one = dict(placement=name, workers_per_device=1, **base)
        out.append(pair(f"{name}: streaming (param, event, depth 1) vs replicated", find(layout="param", delivery="event", prefetch_depth=1, **one), find(placement="replicated", workers_per_device=1)))
        for delivery in ("sync", "event"):
            for depth in (0, 1):
                out.append(pair(f"{name}: param vs flat layout ({delivery}, depth {depth})", find(layout="param", delivery=delivery, prefetch_depth=depth, **one),
                                find(layout="flat", delivery=delivery, prefetch_depth=depth, **one)))
        for layout in ("flat", "param"):
            for depth in (0, 1):
                out.append(pair(f"{name}: event vs sync delivery ({layout}, depth {depth})", find(layout=layout, delivery="event", prefetch_depth=depth, **one),
                                find(layout=layout, delivery="sync", prefetch_depth=depth, **one)))
            for delivery in ("sync", "event"):
                out.append(pair(f"{name}: prefetch depth 1 vs 0 ({layout}, {delivery})", find(layout=layout, delivery=delivery, prefetch_depth=1, **one),
                                find(layout=layout, delivery=delivery, prefetch_depth=0, **one)))
        for W in sorted({r.get("workers_per_device", 1) for r in runs} - {1}):
            for layout, delivery in (VARIANTS[0], VARIANTS[-1]):
                out.append(pair(f"{name}: aligned vs staggered, {W} workers per device ({layout}, {delivery})",
                                find(placement=name, layout=layout, delivery=delivery, workers_per_device=W, schedule="aligned", idle_owners=0),
                                find(placement=name, layout=layout, delivery=delivery, workers_per_device=W, schedule="staggered", idle_owners=0)))
            out.append(pair(f"{name}: new path (param, event) vs first version (flat, sync), {W} workers per device, staggered",
                            find(placement=name, layout="param", delivery="event", workers_per_device=W, schedule="staggered", idle_owners=0),
                            find(placement=name, layout="flat", delivery="sync", workers_per_device=W, schedule="staggered", idle_owners=0)))
        idle = [r for r in runs if r.get("placement") == name and r.get("idle_owners") and (r.get("transport") or "peer") == "peer"]
        if len(idle) == 2:
            out.append(pair(f"{name}: idle source owners, new path vs first version", *sorted(idle, key=lambda r: r["delivery"])))
        for bk in sorted({r.get("transport") for r in runs if r.get("placement") == name} - {None, "peer"}):       # another transfer backend, like for like
            for layout, delivery in VARIANTS:
                for depth in (0, 1):
                    out.append(pair(f"{name}: {bk} vs peer transfers ({layout}, {delivery}, depth {depth})", find(bk, layout=layout, delivery=delivery, prefetch_depth=depth, **one),
                                    find("peer", layout=layout, delivery=delivery, prefetch_depth=depth, **one)))
            for W in sorted({r.get("workers_per_device", 1) for r in runs} - {1}):
                for schedule in ("aligned", "staggered"):
                    out.append(pair(f"{name}: {bk} vs peer transfers, {W} workers per device, {schedule} (param, event)",
                                    find(bk, placement=name, layout="param", delivery="event", workers_per_device=W, schedule=schedule, idle_owners=0),
                                    find("peer", placement=name, layout="param", delivery="event", workers_per_device=W, schedule=schedule, idle_owners=0)))
    return [c for c in out if c is not None]


def bamba(report: dict, expect_research: bool = False, n_devices: int | None = None) -> list[str]:
    if report.get("schema", 1) < SCHEMA:
        return _bamba_v1(report, expect_research, n_devices)
    bad = []
    runs = report.get("runs", [])
    if not runs:
        bad.append("no run in the report")
    for r in runs:
        tag = _tag(r)
        if r.get("identical_to_resident") is not True:
            bad.append(f"{tag}: logits or generated tokens differ from resident (max |d| {r.get('max_abs_dlogit_vs_resident')})")
        if not all(o.get("intact") is True for o in r.get("owners", [{}])):
            bad.append(f"{tag}: an owner's bytes changed")
        if not (r.get("max_abs_dlogit_vs_reference", 1e9) <= MAX_REFERENCE_DLOGIT):
            bad.append(f"{tag}: {r.get('max_abs_dlogit_vs_reference')} from the library forward exceeds {MAX_REFERENCE_DLOGIT}")
        if not (r.get("argmax_agreement", 0.0) >= MIN_ARGMAX_AGREEMENT):
            bad.append(f"{tag}: top-token agreement {r.get('argmax_agreement')} is below {MIN_ARGMAX_AGREEMENT}")
        if r.get("delivery") == "event" and (r.get("worker_device_syncs", 0) or r.get("owner_device_syncs", 0)):
            bad.append(f"{tag}: device-wide synchronization on the event path (workers {r.get('worker_device_syncs')}, owners {r.get('owner_device_syncs')})")
        if r.get("quarantined_slots", 0):
            bad.append(f"{tag}: {r.get('quarantined_slots')} slots were quarantined")
    for r in report.get("concurrent", []):
        tag = "concurrent " + _tag(r)
        if not (r.get("max_abs_dlogit_vs_resident", 1e9) <= MAX_CROSS_PROCESS_DLOGIT) or r.get("argmax_identical_to_resident") is not True:
            bad.append(f"{tag}: a worker's logits differ from resident beyond the cross-process tolerance {MAX_CROSS_PROCESS_DLOGIT} "
                       f"(max |d| {r.get('max_abs_dlogit_vs_resident')}, same top tokens {r.get('argmax_identical_to_resident')})")
        if not all(o.get("intact") is True for o in r.get("owners", [{}])):
            bad.append(f"{tag}: an owner's bytes changed")
        if len(set(r.get("tokens_completed", [0]))) != 1 or not all(r.get("tokens_completed", [0])):
            bad.append(f"{tag}: workers completed different amounts of work ({r.get('tokens_completed')})")
        if r.get("delivery") == "event" and (r.get("worker_device_syncs", 0) or r.get("owner_device_syncs", 0)):
            bad.append(f"{tag}: device-wide synchronization on the event path")
        if r.get("quarantined_slots", 0) or any(g != 0 for g in r.get("owner_allocation_growth", [])):
            bad.append(f"{tag}: quarantined slots or growing owner allocations")
    have = {(r.get("placement"), r.get("layout"), r.get("delivery"), r.get("prefetch_depth"), (r.get("transport") or "peer") if r.get("layout") else None) for r in runs}
    want = {("shared_resident", None, None, 1, None)} | {(f"sharded_stream x{n}", lay, d, depth, bk) for bk in report.get("backends", ["peer"])
                                                          for n in (2, 4) if n_devices is None or n <= n_devices for lay, d in VARIANTS for depth in (0, 1)}
    if n_devices is not None and want - have:
        bad.append(f"missing configurations: {sorted(want - have, key=str)}")
    if expect_research:
        blocks = report.get("research_forward", {}).get("blocks", {})
        if len(blocks) < 3:
            bad.append("the research-forward comparison is missing")
        for blk, v in blocks.items():
            if v.get("identical") is not True:
                bad.append(f"research forward, block {blk}: not identical (max |d| {v.get('max_abs_diff')})")
    return bad


# ---------------------------------------------------------------------------------------------- first-version reports (kept as evidence)
def _synthetic_v1(report: dict, n_devices: int | None = None) -> list[str]:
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


def _bamba_v1(report: dict, expect_research: bool = False, n_devices: int | None = None) -> list[str]:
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
