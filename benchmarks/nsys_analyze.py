"""Read an Nsight Systems capture of benchmarks/trace_forward.py --nvtx and separate, per marked phase of the worker, the time its
kernels actually ran on the device from the gaps between them, and list what other processes (the owners) did on the worker's
GPU meanwhile.

    nsys export --type sqlite -o capture.sqlite capture.nsys-rep
    python benchmarks/nsys_analyze.py capture.sqlite [--json out.json]

For every NVTX range name (resident pass, pipelined pass, serial compute i, serial transfer i) it takes the LAST `--last`
instances (the earlier ones include warm-up) and reports medians of:
  wall          the range on the host
  kernels       number of the worker's kernel launches whose device execution starts in the range
  busy          union of those kernels' device intervals (time the worker's kernels were running)
  span          first kernel start to last kernel end
  idle in span  span minus busy: time inside the phase with none of the worker's kernels running
  others        device time of memory copies and kernels of OTHER processes on the same GPU inside the span (the owners' transfers)
Kernel intervals are CUPTI device timestamps; they are measurements of execution, unlike the host-observed intervals of the trace.
"""
import argparse
import json
import sqlite3
import statistics


def union(iv):
    iv = sorted(iv)
    tot, cur_a, cur_b = 0, None, None
    for a, b in iv:
        if cur_b is None or a > cur_b:
            if cur_b is not None:
                tot += cur_b - cur_a
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    return tot + (cur_b - cur_a if cur_b is not None else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--last", type=int, default=3)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    db = sqlite3.connect(a.db)
    tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    strings = dict(db.execute("select id, value from StringIds"))
    cols = [r[1] for r in db.execute("pragma table_info(NVTX_EVENTS)")]
    rows = db.execute("select start, end, text, textId, globalTid from NVTX_EVENTS where end is not null").fetchall() if "textId" in cols else \
        [(s, e, t, None, g) for s, e, t, g in db.execute("select start, end, text, globalTid from NVTX_EVENTS where end is not null")]
    ranges = {}
    for s, e, text, tid, gtid in rows:
        name = text if text is not None else strings.get(tid)
        ranges.setdefault(name, []).append((s, e, gtid >> 24))        # globalTid = pid-part << 24 | tid: the upper part identifies the process
    ours = [v for k, v in ranges.items() if k and (k.endswith(" pass") or k.startswith("serial "))]     # other libraries (NVSHMEM) emit NVTX ranges of their own, in the owners
    worker = ours[0][0][2] if ours else None
    ranges = {k: v for k, v in ranges.items() if k and (k.endswith(" pass") or k.startswith("serial "))}
    if worker is None:
        raise SystemExit("no NVTX ranges in the capture (run trace_forward.py with --nvtx)")
    kern = db.execute("select start, end, globalPid >> 24, deviceId, streamId from CUPTI_ACTIVITY_KIND_KERNEL").fetchall() if "CUPTI_ACTIVITY_KIND_KERNEL" in tables else []
    mem = db.execute("select start, end, globalPid >> 24, deviceId, bytes from CUPTI_ACTIVITY_KIND_MEMCPY").fetchall() if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables else []
    procs = sorted({k[2] for k in kern} | {m[2] for m in mem})
    out = {"processes_seen": len(procs), "worker_kernels_total": sum(1 for k in kern if k[2] == worker), "phases": {}}
    print(f"processes with device activity: {len(procs)}; kernels of the worker: {out['worker_kernels_total']}; kernels of others: {sum(1 for k in kern if k[2] != worker)}; memory copies: {len(mem)} "
          f"(by others: {sum(1 for m in mem if m[2] != worker)})")
    print(f"{'phase':22s} {'n':>2s} {'wall ms':>8s} {'kernels':>8s} {'busy ms':>8s} {'span ms':>8s} {'idle ms':>8s} {'others: copies':>15s} {'copy ms':>8s} {'kernels':>8s} {'kern ms':>8s}")
    med = statistics.median
    for name in sorted(ranges, key=lambda n: (n.split()[0] != "resident", n)):
        inst = [r for r in ranges[name] if r[2] == worker][-a.last:]
        acc = {k: [] for k in ("wall", "kernels", "busy", "span", "idle", "o_copies", "o_copy", "o_kern", "o_kern_t")}
        for s, e, _ in inst:
            mine = [(k[0], k[1]) for k in kern if k[2] == worker and k[3] == a.device and s <= k[0] <= e]
            if not mine:
                continue
            lo, hi = min(x[0] for x in mine), max(x[1] for x in mine)
            oc = [(m[0], m[1]) for m in mem if m[2] != worker and m[3] == a.device and m[1] >= lo and m[0] <= hi]
            ok = [(k[0], k[1]) for k in kern if k[2] != worker and k[3] == a.device and k[1] >= lo and k[0] <= hi]
            busy = union(mine)
            for key, v in (("wall", (e - s) / 1e6), ("kernels", len(mine)), ("busy", busy / 1e6), ("span", (hi - lo) / 1e6), ("idle", (hi - lo - busy) / 1e6),
                           ("o_copies", len(oc)), ("o_copy", union(oc) / 1e6), ("o_kern", len(ok)), ("o_kern_t", union(ok) / 1e6)):
                acc[key].append(v)
        if not acc["wall"]:
            continue
        m = {k: med(v) for k, v in acc.items()}
        out["phases"][name] = {**m, "instances": len(acc["wall"])}
        print(f"{name:22s} {len(acc['wall']):2d} {m['wall']:8.3f} {m['kernels']:8.0f} {m['busy']:8.3f} {m['span']:8.3f} {m['idle']:8.3f} {m['o_copies']:15.0f} {m['o_copy']:8.3f} {m['o_kern']:8.0f} {m['o_kern_t']:8.3f}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
