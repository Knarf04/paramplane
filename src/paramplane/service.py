"""Service: resolve a placement, start one owner process per device, publish the cohort when every owner is ready (DESIGN.md §4, §11).

    service = Service.from_checkpoint(checkpoint, Placement.shared_resident("cuda:0"))
    service.serve("/run/user/1000/paramplane/model.sock")          # blocks; `paramplane stop <endpoint>` or SIGTERM ends it

Startup is transactional: the cohort file `<endpoint>.json` appears only after every owner has loaded, verified and (sharded mode)
mapped its peers. If any owner fails to start, or dies later, the remaining owners are stopped and the cohort file is removed: a
cohort is never silently reduced to fewer devices or switched to another mode. Owner processes are created with `spawn`.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import signal
import threading
import time
import uuid

from . import precision, protocol
from .errors import BackendUnavailable, OwnerLost, ParamPlaneError
from .manifest import Manifest, build_manifest, checkpoint_source
from .placement import Placement, Plan, auto, resolve


class Service:
    def __init__(self, manifest: Manifest, source, plan: Plan, options: dict | None = None):
        self.manifest, self.source, self.plan, self.options = manifest, source, plan, dict(options or {})
        self.procs: list[mp.Process] = []
        self.lost: list[str] = []
        self.exitcodes: list[int | None] = []                            # of the owner processes, after they ended
        self._stopping = True
        self.endpoint: str | None = None
        self.cohort: dict | None = None

    @classmethod
    def from_checkpoint(cls, checkpoint, placement: Placement | None = None, storage: str = "checkpoint", units=None, ties=(), meta=None,
                        manifest: Manifest | None = None, devices=None, modes=("shared_resident", "replicated", "sharded_stream"),
                        worker_bytes_per_device: int = 0, overhead_bytes: int = 0, buffer_bytes_per_device: int | None = None,
                        check_capacity: bool = True, options: dict | None = None, layout: str = "param", delivery: str = "event") -> "Service":
        """checkpoint: a directory / file(s) of safetensors, or a mapping name -> tensor. Give either an explicit `placement` (strict) or
        `devices` with an ordered list of allowed `modes` (the first that fits is chosen and reported in `service.plan.reasons`).
        units: {unit: tensor names} or a function of the checkpoint's names (required for sharded_stream).
        layout / delivery: what the automatic planner uses when it selects sharded_stream (an explicit placement carries its own)."""
        precision.check(storage=storage)
        source = checkpoint_source(checkpoint)
        if manifest is None:
            manifest = build_manifest(source, ties=ties, units=units, meta=meta)
        elif units is not None:
            manifest = manifest.with_units(units)
        if placement is not None:
            if placement.mode == "private_reference":
                raise ParamPlaneError("private_reference is not a service: use paramplane.private_reference() in the worker")
            plan = resolve(manifest, placement, worker_bytes_per_device, overhead_bytes, check_capacity)
        elif devices is not None:
            plan = auto(manifest, devices, worker_bytes_per_device, overhead_bytes, modes, buffer_bytes_per_device, layout, delivery)
        else:
            raise ParamPlaneError("give a placement, or devices for the automatic planner")
        return cls(manifest, source, plan, options)

    # ---- lifecycle
    def start(self, endpoint: str, ready_timeout: float = 3600.0) -> "Service":
        """Start the owners and return when the cohort is published. Raises (after stopping every owner) if any owner fails to start."""
        endpoint = os.path.abspath(endpoint)
        os.makedirs(os.path.dirname(endpoint), exist_ok=True)
        if os.path.exists(protocol.cohort_file(endpoint)):
            old = json.load(open(protocol.cohort_file(endpoint)))
            if any(protocol.pid_alive(o["pid"]) for o in old.get("owners", [])):
                raise ParamPlaneError(f"a cohort is already published at {endpoint}")
            os.remove(protocol.cohort_file(endpoint))
        key = os.urandom(32)
        fd = os.open(protocol.key_file(endpoint), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.write(fd, key)
        os.close(fd)
        cohort_id = uuid.uuid4().hex
        plan, n = self.plan, len(self.plan.devices)
        ctx = mp.get_context("spawn")
        pipes = []
        for d in plan.devices:
            cfg = {"mode": plan.placement.mode, "rank": d.rank, "n_owners": n, "device": d.device,
                   "slots": d.slots, "slot_bytes": d.slot_bytes, "staging_bytes": d.staging_bytes, "endpoint": endpoint, "cohort": cohort_id, "key": key,
                   "peer_devices": [x.device for x in plan.devices], "options": self.options}
            if plan.placement.mode == "sharded_stream":
                cfg.update(layout={"kind": plan.placement.layout, "params": plan.placement.layout_params(), "identity": plan.layout["identity"]},
                           delivery=plan.placement.delivery, transport=plan.placement.backend)
            parent, child = ctx.Pipe(duplex=False)
            from .owner import run_owner
            p = ctx.Process(target=run_owner, args=(self.manifest.to_json(), self.source, cfg, child), name=f"paramplane-owner-{d.rank}")
            p.start()
            child.close()
            self.procs.append(p)
            pipes.append(parent)
        self.endpoint = endpoint
        statuses = []
        deadline = time.time() + ready_timeout
        try:
            got: dict[int, dict] = {}
            while len(got) < n:                                          # every owner is watched at once: one failure ends the startup of all
                for rank, (p, pipe) in enumerate(zip(self.procs, pipes)):
                    if rank in got:
                        continue
                    if pipe.poll(0.05):
                        kind, payload = pipe.recv()
                        if kind != "ready":
                            raise BackendUnavailable(f"owner {rank} failed to start: {payload}")
                        got[rank] = payload
                    elif not p.is_alive():
                        raise BackendUnavailable(f"owner {rank} exited during startup (exit code {p.exitcode})")
                if time.time() > deadline:
                    raise BackendUnavailable(f"owners {sorted(set(range(n)) - set(got))} were not ready after {ready_timeout:.0f}s")
            statuses = [got[r] for r in range(n)]
        except BaseException:
            self._kill()
            raise
        self.cohort = {"protocol": protocol.VERSION, "cohort": cohort_id, "endpoint": endpoint, "mode": plan.placement.mode, "backend": plan.placement.backend,
                       "layout": plan.layout, "delivery": plan.placement.delivery if plan.placement.mode == "sharded_stream" else None,
                       "checkpoint": self.manifest.identity, "checkpoint_bytes": self.manifest.total_bytes, "plan": plan.report(), "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       "owners": [{"rank": s["rank"], "pid": s["pid"], "device": s["device"], "device_identity": s["device_identity"], "incarnation": s["incarnation"],
                                   "socket": protocol.owner_socket(endpoint, s["rank"], n), "source_range": s["source_range"]} for s in statuses]}
        tmp = protocol.cohort_file(endpoint) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.cohort, f, indent=1)
        os.replace(tmp, protocol.cohort_file(endpoint))                # publication is atomic
        self._stopping = False
        threading.Thread(target=self._supervise, daemon=True, name="paramplane-supervisor").start()
        return self

    def _supervise(self) -> None:
        """Runs for the life of a started cohort, also when the caller does not block in serve(): the loss of any owner ends the
        cohort at once (file removed, remaining owners stopped), so no new client can attach to a partial cohort."""
        procs = list(self.procs)
        while not self._stopping and all(p.is_alive() for p in procs):
            time.sleep(0.1)
        if not self._stopping:
            self.lost = [p.name for p in procs if not p.is_alive()]
            self._kill()

    def serve(self, endpoint: str, ready_timeout: float = 3600.0) -> None:
        """Start, then supervise until the owners stop (a `stop` request, SIGTERM / SIGINT here, or the loss of any owner)."""
        self.start(endpoint, ready_timeout)
        print(json.dumps({"paramplane": "serving", "endpoint": self.endpoint, **{k: self.cohort[k] for k in ("mode", "checkpoint", "owners")}, "reasons": self.plan.reasons}), flush=True)
        stop = []
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.append(1))
        while not stop and self.alive():
            time.sleep(0.2)
        self.stop(force=True)

    def alive(self) -> bool:
        return bool(self.procs) and all(p.is_alive() for p in self.procs)

    def stop(self, drain_timeout: float = 30.0, force: bool = False) -> bool:
        """Ask every owner to drain and stop. Returns False (and leaves the cohort up) when sessions remain and force is not set."""
        if self.endpoint is None:
            return True
        self._stopping = True
        if self.alive():
            if not stop(self.endpoint, drain_timeout, force):
                self._stopping = False
                threading.Thread(target=self._supervise, daemon=True, name="paramplane-supervisor").start()
                return False
            for p in self.procs:
                p.join(timeout=60)
        self._kill()                                                     # an owner is gone: the cohort is invalid, the others are ended
        return True

    def _kill(self) -> None:
        for p in self.procs:
            if p.is_alive():
                p.terminate()
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.kill()
                p.join(timeout=10)
        import glob
        if self.procs:
            self.exitcodes = [p.exitcode for p in self.procs]
        for p in self.procs:                                             # host-memory allocations of an owner that died without cleaning up
            for path in glob.glob(f"/dev/shm/paramplane-{p.pid}-*"):
                try:
                    os.remove(path)
                except OSError:
                    pass
        if self.endpoint is not None:
            n = len(self.procs)
            for path in [protocol.cohort_file(self.endpoint), protocol.key_file(self.endpoint)] + [protocol.owner_socket(self.endpoint, r, n) for r in range(n)]:
                try:                                                     # the supervisor thread and stop() may both get here
                    os.remove(path)
                except FileNotFoundError:
                    pass
        self.procs = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop(force=True)


# ---------------------------------------------------------------------------------------------- CPU-only inspection of a running cohort
def read_cohort(endpoint: str) -> dict:
    endpoint = os.path.abspath(endpoint)
    path = protocol.cohort_file(endpoint)
    if not os.path.exists(path):
        raise OwnerLost(f"no cohort is published at {endpoint}")
    cohort = json.load(open(path))
    if cohort.get("protocol") != protocol.VERSION:
        from .errors import IdentityMismatch
        raise IdentityMismatch(f"the cohort speaks protocol {cohort.get('protocol')}, this package {protocol.VERSION}")
    return cohort


def _key(endpoint: str) -> bytes:
    with open(protocol.key_file(os.path.abspath(endpoint)), "rb") as f:
        return f.read()


def trace(endpoint: str, clear: bool = True) -> list[dict]:
    """The owners' recorded transfer and acquire intervals (owners started with options={"trace": True}), each tagged with its rank."""
    cohort = read_cohort(endpoint)
    out = []
    for o in cohort["owners"]:
        ch = protocol.Channel(o["socket"], _key(endpoint), cohort["cohort"], timeout=120.0)
        try:
            out += [{**e, "owner": o["rank"]} for e in ch.ask("trace", clear=clear)["trace"]]
        finally:
            ch.close()
    return out


def status(endpoint: str, verify: bool = False, full: bool = False, reset: bool = False) -> dict:
    """Status of every owner of a cohort; with verify each owner recomputes its checksums. reset: the owners start a new window of
    latency samples after answering. Needs no CUDA in this process."""
    cohort = read_cohort(endpoint)
    out = {"cohort": cohort, "owners": []}
    for o in cohort["owners"]:
        ch = protocol.Channel(o["socket"], _key(endpoint), cohort["cohort"], timeout=600.0)
        try:
            st = ch.ask("status", reset=reset)["status"]
            if verify:
                st["verify"] = {k: v for k, v in ch.ask("verify", full=full).items() if k != "ok"}
            out["owners"].append(st)
        finally:
            ch.close()
    return out


def stop(endpoint: str, drain_timeout: float = 30.0, force: bool = False) -> bool:
    """Stop a cohort. Without force, owners with attached sessions keep running and this returns False."""
    cohort = read_cohort(endpoint)
    key = _key(endpoint)
    if not force:                                                    # all or nothing: do not stop some owners while others still have sessions
        if any(st["sessions"] for st in status(endpoint)["owners"]):
            deadline = time.time() + drain_timeout
            while time.time() < deadline and any(st["sessions"] for st in status(endpoint)["owners"]):
                time.sleep(0.2)
            if any(st["sessions"] for st in status(endpoint)["owners"]):
                return False
    for o in cohort["owners"]:                                       # phase one, on every owner: drop the mappings of the other owners' memory
        try:
            ch = protocol.Channel(o["socket"], key, cohort["cohort"], timeout=drain_timeout + 120.0)
            try:
                ch.ask("release_peers")
            finally:
                ch.close()
        except OwnerLost:
            pass
    for o in cohort["owners"]:                                       # phase two: only now may an owner free its source and exit
        try:
            ch = protocol.Channel(o["socket"], key, cohort["cohort"], timeout=drain_timeout + 60.0)
            try:
                ch.ask("stop", drain_timeout=drain_timeout if force else 1.0, force=True)
            finally:
                ch.close()
        except OwnerLost:
            pass
    deadline = time.time() + 60
    while time.time() < deadline and any(protocol.pid_alive(o["pid"]) and _is_owner(o["pid"]) for o in cohort["owners"]):
        time.sleep(0.1)
    for path in (protocol.cohort_file(os.path.abspath(endpoint)), protocol.key_file(os.path.abspath(endpoint))):
        if os.path.exists(path):
            os.remove(path)
    return True


def _is_owner(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(") ")[-1].split()[0] != "Z"            # a zombie has stopped
    except OSError:
        return False
