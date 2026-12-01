"""Command line: paramplane serve | status | stop | inspect.

    paramplane serve --checkpoint DIR --endpoint /run/user/1000/paramplane/m.sock --mode shared_resident --devices cuda:0
    paramplane serve --checkpoint DIR --endpoint E --mode sharded_stream --devices cuda:0 cuda:1 --units model.embed_tokens 'model.layers.*' lm_head
    paramplane serve ... --mode sharded_stream --layout flat --delivery sync            the first version's path, for comparison
    paramplane status E [--verify] [--full]
    paramplane stop E [--force]
    paramplane inspect --checkpoint DIR --devices cuda:0 cuda:1 [--worker-bytes N]     the plan the automatic planner would choose; starts nothing
    paramplane inspect ... --mode sharded_stream --units ... --layout-json FILE         also write the full source layout (every piece of every tensor)
"""
from __future__ import annotations

import argparse
import json
import sys


def _service(a, check_capacity=True):
    from .adapters import prefix_units
    from .placement import Placement
    from .service import Service
    units = prefix_units(a.units) if a.units else None
    ties = [t.split("=") for t in (a.tie or [])]
    common = dict(units=units, ties=ties, worker_bytes_per_device=a.worker_bytes, check_capacity=check_capacity)
    if getattr(a, "mode", "auto") == "auto":
        return Service.from_checkpoint(a.checkpoint, devices=a.devices, buffer_bytes_per_device=a.buffer_bytes, layout=a.layout, delivery=a.delivery, **common)
    if a.mode == "shared_resident":
        pl = Placement.shared_resident(a.devices[0])
    elif a.mode == "replicated":
        pl = Placement.replicated(a.devices)
    else:
        extra = {"min_shard_bytes": a.min_shard_bytes} if a.min_shard_bytes is not None else {}
        pl = Placement.sharded_stream(a.devices, buffer_bytes_per_device=a.buffer_bytes, slots=a.slots, layout=a.layout, delivery=a.delivery, **extra)
    return Service.from_checkpoint(a.checkpoint, pl, **common)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="paramplane", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("serve", "inspect"):
        p = sub.add_parser(name)
        p.add_argument("--checkpoint", required=True, help="directory or file(s) of safetensors")
        p.add_argument("--devices", nargs="+", required=True, help="cuda:N or GPU-<uuid>, one owner each")
        p.add_argument("--mode", default="auto", choices=("auto", "shared_resident", "replicated", "sharded_stream"))
        p.add_argument("--units", nargs="*", help="module paths in execution order ('*' = one unit per match); required for sharded_stream")
        p.add_argument("--tie", nargs="*", help="tied names, as a=b")
        p.add_argument("--worker-bytes", type=int, default=0, help="declared private memory of the workers per device")
        p.add_argument("--buffer-bytes", type=int, default=None, help="sharded_stream: slot pool budget per device")
        p.add_argument("--slots", type=int, default=None)
        p.add_argument("--layout", default="param", choices=("param", "flat"), help="sharded_stream: per-parameter dimension-0 shards (default) or byte ranges of the arena")
        p.add_argument("--delivery", default="event", choices=("event", "sync"), help="sharded_stream: asynchronous, event-ordered (default) or device-synchronized")
        p.add_argument("--min-shard-bytes", type=int, default=None, help="layout param: tensors smaller than this stay whole on one owner (default 65536)")
        if name == "inspect":
            p.add_argument("--layout-json", default=None, help="write the full source layout of a sharded plan to this file")
        if name == "serve":
            p.add_argument("--endpoint", required=True)
    p = sub.add_parser("status"); p.add_argument("endpoint"); p.add_argument("--verify", action="store_true"); p.add_argument("--full", action="store_true")
    p = sub.add_parser("stop"); p.add_argument("endpoint"); p.add_argument("--force", action="store_true"); p.add_argument("--drain-timeout", type=float, default=30.0)
    a = ap.parse_args(argv)
    from . import service
    if a.cmd == "serve":
        _service(a).serve(a.endpoint)
        return 0
    if a.cmd == "inspect":
        svc = _service(a)
        print(json.dumps({"manifest": svc.manifest.summary(), "plan": svc.plan.report()}, indent=1))
        if a.layout_json:
            lay = svc.plan.placement.build_layout(svc.manifest)
            if lay is None:
                print("the plan is not sharded: there is no source layout to write", file=sys.stderr)
                return 1
            with open(a.layout_json, "w") as f:
                f.write(lay.to_json())
        return 0
    if a.cmd == "status":
        st = service.status(a.endpoint, verify=a.verify or a.full, full=a.full)
        print(json.dumps(st, indent=1))
        return 0 if not (a.verify or a.full) or all(o["verify"]["intact"] for o in st["owners"]) else 2
    if a.cmd == "stop":
        ok = service.stop(a.endpoint, a.drain_timeout, a.force)
        print("stopped" if ok else "sessions are still attached: not stopped (use --force to invalidate them)")
        return 0 if ok else 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
