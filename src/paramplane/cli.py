"""Command line: paramplane serve | status | stop | inspect.

    paramplane serve --checkpoint DIR --endpoint /run/user/1000/paramplane/m.sock --mode shared_resident --devices cuda:0
    paramplane serve --checkpoint DIR --endpoint E --mode sharded_stream --devices cuda:0 cuda:1 --units model.embed_tokens 'model.layers.*' lm_head
    paramplane status E [--verify] [--full]
    paramplane stop E [--force]
    paramplane inspect --checkpoint DIR --devices cuda:0 cuda:1 [--worker-bytes N]     the plan the automatic planner would choose; starts nothing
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
        return Service.from_checkpoint(a.checkpoint, devices=a.devices, buffer_bytes_per_device=a.buffer_bytes, **common)
    if a.mode == "shared_resident":
        pl = Placement.shared_resident(a.devices[0])
    elif a.mode == "replicated":
        pl = Placement.replicated(a.devices)
    else:
        pl = Placement.sharded_stream(a.devices, buffer_bytes_per_device=a.buffer_bytes, slots=a.slots)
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
