"""An owner: one process on one device that holds checkpoint bytes and serves local workers (DESIGN.md §3, §4, §8, §9).

Resident owner (shared_resident, replicated): holds the whole arena; a worker maps it once in `hello`. No per-layer traffic.
Sharded owner (sharded_stream): holds one byte range; maps its peers' ranges once at start (one-sided: a peer does nothing per
request); materializes whole units for its local workers into a bounded pool of slots, coalescing equal requests, with optional
prefetch. Completion is synchronous in this version: a fill is published READY only after the device finished the copies, and a
worker reports release only after its own device work finished, so a slot is never overwritten under a reader.

The owner must outlive its sessions. It never writes its source bytes after loading.
"""
from __future__ import annotations

import os
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Listener

import torch

from . import protocol
from .backends import backend_for
from .diagnostics import checksum_tensor, view
from .errors import (BackendUnavailable, CapacityExceeded, IdentityMismatch, OwnerLost, ParamPlaneError, ProtocolError, StaleGeneration)
from .lifecycle import Pool, State
from .manifest import Manifest
from .placement import pieces


class Session:
    def __init__(self, sid: str, pid: int | None, worker: str | None):
        self.id, self.pid, self.worker = sid, pid, worker
        self.responses: dict[int, dict] = {}
        self.closed = False


class Owner:
    def __init__(self, manifest: Manifest, source, cfg: dict):
        """cfg: mode, rank, n_owners, device, ranges, slots, slot_bytes, endpoint, cohort, key, peer_devices, options."""
        self.manifest, self.source, self.cfg = manifest, source, cfg
        self.mode, self.rank, self.n = cfg["mode"], cfg["rank"], cfg["n_owners"]
        self.device = cfg["device"]
        self.backend = backend_for(self.device)
        self.ranges = [tuple(r) for r in cfg["ranges"]]
        self.lo, self.hi = self.ranges[self.rank]
        self.cohort, self.key, self.endpoint = cfg["cohort"], cfg["key"], cfg["endpoint"]
        self.opt = {"acquire_timeout": 120.0, "fill_delay": 0.0, "transfer_threads": 1, "demand_reserve": 1, "tickets_per_session": 2, **cfg.get("options", {})}
        self.incarnation = uuid.uuid4().hex
        self.streaming = self.mode == "sharded_stream"
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.sessions: dict[str, Session] = {}
        self.queue: list[str] = []
        self.draining = False
        self.lost: str | None = None                                 # set when a peer owner is gone: this owner's cohort is invalid
        self.releasing = False                                       # coordinated shutdown has begun: peers closing is expected
        self.peer_channels: list = []
        self.stopped = threading.Event()
        self.sources: dict[int, torch.Tensor] = {}
        self.pool = Pool(cfg["slots"]) if self.streaming else None
        self.slot_bufs: list[torch.Tensor] = []
        self.stats = {"sessions_total": 0, "bytes_transferred": 0, "peer_bytes": 0, "fill_seconds": 0.0, "quarantined_slots": 0}
        self.started = time.time()

    # ---------------------------------------------------------------------------------------- loading
    def load(self) -> None:
        """Read this owner's byte range into device storage, one tensor at a time, and check every whole tensor against the manifest."""
        n = self.hi - self.lo
        arena = self.backend.alloc(n, self.device)
        if n:
            arena.zero_()                                            # padding between tensors is zero
        for spec in sorted(self.manifest.tensors.values(), key=lambda s: s.offset):
            a, b = max(spec.offset, self.lo), min(spec.offset + spec.nbytes, self.hi)
            if a >= b:
                continue
            t = self.source.read(spec.name)
            if str(t.dtype).removeprefix("torch.") != spec.dtype or tuple(t.shape) != spec.shape:
                raise IdentityMismatch(f"{spec.name}: the checkpoint now holds {t.dtype}{tuple(t.shape)}, the manifest {spec.dtype}{spec.shape}")
            raw = t.detach().contiguous().reshape(-1).view(torch.uint8)
            whole = a == spec.offset and b == spec.offset + spec.nbytes
            arena[a - self.lo:b - self.lo].copy_(raw[a - spec.offset:b - spec.offset])
            # The WHOLE tensor is checked against the manifest, also when only a part of it belongs to this owner's range: otherwise a
            # checkpoint that changed after the manifest was built would pass wherever a tensor crosses a shard boundary.
            got = checksum_tensor(arena[a - self.lo:b - self.lo]) if whole else checksum_tensor(raw.to(arena.device))
            if got != spec.checksum:
                raise IdentityMismatch(f"{spec.name}: the checkpoint's bytes do not carry the manifest's checksum (the checkpoint changed after the manifest was built?)")
        self.backend.sync(self.device)
        self.arena = arena
        self.sources[self.rank] = arena
        self.load_checksum = checksum_tensor(arena, self.lo)
        self.source = None                                           # no host copy is kept
        if self.streaming:
            self.slot_bufs = [self.backend.alloc(self.cfg["slot_bytes"], self.device) for _ in range(self.cfg["slots"])]
            self.executor = ThreadPoolExecutor(max_workers=int(self.opt["transfer_threads"]), thread_name_prefix="paramplane-transfer")

    def connect_peers(self, timeout: float = 600.0) -> None:
        """Map every peer's published source range (sharded mode). After this no peer takes part in a request."""
        for rank in range(self.n):
            if rank == self.rank:
                continue
            path = protocol.owner_socket(self.endpoint, rank, self.n)
            deadline = time.time() + timeout
            while True:
                try:
                    ch = protocol.Channel(path, self.key, self.cohort, timeout=60.0)
                    break
                except OwnerLost:
                    if self.stopped.is_set():
                        raise BackendUnavailable(f"owner {self.rank}: stopped while waiting for peer owner {rank}")
                    if time.time() > deadline:
                        raise BackendUnavailable(f"owner {self.rank}: peer owner {rank} did not come up at {path}")
                    time.sleep(0.1)
            try:
                r = ch.ask("peer_source", rank=self.rank)
            except BaseException:
                ch.close()
                raise
            self.peer_channels.append(ch)                            # kept open: its end is how this owner learns that the peer is gone
            threading.Thread(target=self._watch_peer, args=(rank, ch), daemon=True, name=f"paramplane-peer-{rank}").start()
            if tuple(r["range"]) != self.ranges[rank] or r["identity"] != self.manifest.identity:
                raise IdentityMismatch(f"peer owner {rank} serves another range or checkpoint")
            src = self.backend.import_(r["handle"], None)             # the peer's allocation, mapped on the peer's device
            if src.numel() != self.ranges[rank][1] - self.ranges[rank][0]:
                raise IdentityMismatch(f"peer owner {rank} published {src.numel()} bytes for a range of {self.ranges[rank][1] - self.ranges[rank][0]}")
            self.sources[rank] = src

    def _watch_peer(self, rank: int, ch) -> None:
        """Blocks until the peer's end of the connection closes. The peer's memory is then gone (or going): nothing may read it."""
        try:
            protocol._deadline(ch.conn.fileno(), 0)                  # no deadline: this read ends only with the peer
            ch.conn.deadline = None
            ch.conn.recv()
        except Exception:
            pass
        if self.stopped.is_set() or self.releasing:
            return
        with self.cond:
            if self.lost is None:
                self.lost = f"peer owner {rank} is gone; this cohort is invalid"
            self.cond.notify_all()

    def _check_alive(self) -> None:
        if self.lost is not None:
            raise OwnerLost(self.lost)
        if self.draining:
            raise OwnerLost("the owner is shutting down")

    # ---------------------------------------------------------------------------------------- serving
    def serve(self, ready=None) -> None:
        path = protocol.owner_socket(self.endpoint, self.rank, self.n)
        if os.path.exists(path):
            os.remove(path)
        old = os.umask(0o177)
        try:
            listener = Listener(path, family="AF_UNIX", authkey=self.key, backlog=128)
        finally:
            os.umask(old)
        self.listener = listener
        threading.Thread(target=self._accept_loop, daemon=True, name="paramplane-accept").start()
        if self.streaming:
            self.connect_peers()
        self.ready = True
        if ready is not None:
            ready(self.status())
        self.stopped.wait()
        try:
            listener.close()
        finally:
            if os.path.exists(path):
                os.remove(path)
        for ch in self.peer_channels:
            ch.close()
        if self.streaming:
            self.executor.shutdown(wait=True)                        # no transfer is left writing a slot (a second shutdown is a no-op)
        self.backend.sync(self.device)
        self.sources.clear()
        self.slot_bufs = []
        self.arena = None
        self.backend.close()

    def _accept_loop(self) -> None:
        while not self.stopped.is_set():
            try:
                conn = self.listener.accept()
            except Exception:                                        # failed handshake or closed listener
                if self.stopped.is_set():
                    return
                continue
            threading.Thread(target=self._connection, args=(conn,), daemon=True, name="paramplane-conn").start()

    def _connection(self, conn) -> None:
        pid = protocol.peer_pid(conn)
        sess: Session | None = None
        try:
            while True:
                try:
                    msg = conn.recv()
                except (EOFError, OSError):
                    break
                try:
                    if not isinstance(msg, dict) or msg.get("v") != protocol.VERSION:
                        raise ProtocolError(f"protocol version {msg.get('v') if isinstance(msg, dict) else '?'} is not {protocol.VERSION}")
                    if msg.get("cohort") not in (None, self.cohort):
                        raise IdentityMismatch("the request is for another cohort incarnation")
                    op, req = msg.get("op"), msg.get("req")
                    if sess is not None and req in sess.responses:
                        resp = sess.responses[req]                   # a retried request: the first answer again
                    else:
                        if op == "hello":
                            sess, resp = self._hello(msg, pid)
                        else:
                            resp = self._dispatch(op, msg, sess)
                        if sess is not None and op in ("acquire", "release", "prefetch", "cancel"):
                            sess.responses[req] = resp
                            while len(sess.responses) > 64:
                                sess.responses.pop(next(iter(sess.responses)))
                except Exception as e:
                    if not isinstance(e, ParamPlaneError):
                        traceback.print_exc()
                    resp = protocol.error_response(e)
                try:
                    conn.send(resp)
                except (OSError, BrokenPipeError):
                    break
                if msg.get("op") in ("bye", "stop") and resp.get("ok"):
                    break
        finally:
            conn.close()
            if sess is not None:
                self._end_session(sess, pid)

    def _end_session(self, sess: Session, pid: int | None) -> None:
        with self.cond:
            if sess.id not in self.sessions:
                return
            del self.sessions[sess.id]
            if self.pool is not None:
                if sess.closed:
                    self.pool.end_session(sess.id)
                else:
                    deadline = time.time() + 2.0                     # the connection dropped: reclaim only when the process is verified gone
                    while protocol.pid_alive(pid) and time.time() < deadline:
                        self.cond.wait(0.05)
                    if protocol.pid_alive(pid):
                        self.stats["quarantined_slots"] += len(self.pool.quarantine_session(sess.id))
                    self.pool.end_session(sess.id)
            self.cond.notify_all()

    # ---------------------------------------------------------------------------------------- requests
    def _hello(self, msg: dict, pid: int | None):
        self._check_alive()
        expect = msg.get("expect_identity")
        if expect is not None and expect != self.manifest.identity:
            raise IdentityMismatch(f"the owner serves checkpoint {self.manifest.identity[:16]}, the client expects {expect[:16]}")
        if msg.get("device_identity") != self.backend.identity(self.device):
            raise IdentityMismatch(f"this owner serves device {self.backend.identity(self.device)}; a worker on {msg.get('device_identity')} must use its own device's owner")
        sess = Session(uuid.uuid4().hex, pid, msg.get("worker"))
        with self.lock:
            self.sessions[sess.id] = sess
            self.stats["sessions_total"] += 1
        resp = {"ok": True, "session": sess.id, "incarnation": self.incarnation, "rank": self.rank, "mode": self.mode, "manifest": self.manifest.to_json(),
                "device_identity": self.backend.identity(self.device), "source_range": (self.lo, self.hi), "load_checksum": self.load_checksum}
        if self.streaming:
            resp["slots"] = [self.backend.export(b) for b in self.slot_bufs]
            resp["slot_bytes"] = self.cfg["slot_bytes"]
        else:
            resp["arena"] = self.backend.export(self.arena)
        return sess, resp

    def _dispatch(self, op: str, msg: dict, sess: Session | None) -> dict:
        if op == "status":
            return {"ok": True, "status": self.status()}
        if op == "verify":
            return {"ok": True, **self.verify(full=bool(msg.get("full")))}
        if op == "peer_source":
            self._check_alive()
            return {"ok": True, "handle": self.backend.export(self.arena), "range": (self.lo, self.hi), "identity": self.manifest.identity}
        if op == "stop":
            return self._stop(float(msg.get("drain_timeout", 30.0)), bool(msg.get("force")))
        if op == "release_peers":
            return self._release_peers()
        if sess is None or sess.id != msg.get("session"):
            raise ProtocolError(f"'{op}' needs a session (send hello first)")
        if op == "bye":
            sess.closed = True                                       # the client states that its device work on every lease has finished
            self._end_session(sess, None)                            # ended before the answer: a closed session is gone when close() returns
            return {"ok": True}
        if not self.streaming:
            raise ProtocolError(f"'{op}' is a streaming request; this owner is resident ({self.mode})")
        if op in ("acquire", "prefetch"):
            self._check_alive()
        if op == "acquire":
            return {"ok": True, "leases": self._acquire(sess, list(msg["units"]), f"{sess.id}:{msg['req']}", msg.get("wait"))}
        if op == "release":
            with self.cond:
                for lease in msg["leases"]:
                    self.pool.release(lease, sess.id)
                self.cond.notify_all()
            return {"ok": True}
        if op == "prefetch":
            return {"ok": True, "ticket": self._prefetch(sess, msg["unit"])}
        if op == "cancel":
            with self.cond:
                self.pool.drop_ticket(msg["ticket"])
                self.cond.notify_all()
            return {"ok": True}
        raise ProtocolError(f"unknown request {op!r}")

    # ---------------------------------------------------------------------------------------- streaming
    def _start_fill(self, slot, unit: str) -> None:
        self.pool.reserve(slot, unit)
        gen = self.pool.begin_fill(slot)
        self.executor.submit(self._fill, slot.index, gen, unit)

    def _fill(self, index: int, generation: int, unit: str) -> None:
        """Transfer thread: reconstruct one unit in a slot from the local range and the mapped peer ranges."""
        err = None
        t0 = time.time()
        moved = remote = 0
        try:
            if self.opt["fill_delay"]:
                time.sleep(float(self.opt["fill_delay"]))
            if self.lost is not None:
                raise OwnerLost(self.lost)
            buf = self.slot_bufs[index]
            done = set()
            for placed in self.manifest.unit_layout(unit):
                spec = placed.spec
                if spec.name in done:
                    continue
                done.add(spec.name)
                for rank, a, b in pieces(spec.offset, spec.nbytes, self.ranges):
                    lo = self.ranges[rank][0]
                    dst = buf[placed.slot_offset + a - spec.offset:placed.slot_offset + b - spec.offset]
                    dst.copy_(self.sources[rank][a - lo:b - lo])
                    moved += b - a
                    remote += (b - a) if rank != self.rank else 0
            self.backend.sync(self.device)                           # readiness: the slot's bytes are final on this device
            for rank, src in self.sources.items():
                if rank != self.rank and src.is_cuda and src.device != buf.device:
                    torch.cuda.synchronize(src.device)
        except Exception as e:                                       # reported to the waiting requests; the slot is retired
            traceback.print_exc()
            err = f"{type(e).__name__}: {e}"
        with self.cond:
            self.stats["bytes_transferred"] += moved
            self.stats["peer_bytes"] += remote
            self.stats["fill_seconds"] += time.time() - t0
            self.pool.finish_fill(self.pool.slots[index], generation, err)
            self.cond.notify_all()

    def _acquire(self, sess: Session, units: list[str], tag: str, timeout: float | None) -> list[dict]:
        """Atomic reservation of a working set, then leases on the finished generations. Blocks at most `timeout` seconds."""
        pool = self.pool
        units = list(dict.fromkeys(units))
        for u in units:
            if u not in self.manifest.units:
                raise ProtocolError(f"unknown unit {u!r}")
        held = sum(1 for (_, _, s) in pool.leases.values() if s == sess.id)
        if len(units) + held > len(pool.slots):
            raise CapacityExceeded(f"a working set of {len(units)} units plus {held} held leases cannot fit {len(pool.slots)} slots; "
                                   "release held units first or request the whole set with use_many")
        deadline = time.time() + float(self.opt["acquire_timeout"] if timeout is None else timeout)
        with self.cond:
            self.queue.append(tag)
            try:
                while True:
                    self._check_alive()
                    need = [u for u in units if pool.live(u) is None]
                    if not need or self.queue[0] == tag:             # coalesced requests pass; new slots are granted in arrival order
                        if len(pool.free()) < len(need):
                            for s in pool.speculative():             # demand takes back generations that only prefetch holds
                                if s.unit not in units:
                                    for t in list(s.tickets):
                                        pool.drop_ticket(t)
                        free = pool.free()
                        if len(free) >= len(need):
                            for u, s in zip(need, free):
                                self._start_fill(s, u)
                            slots = [pool.live(u) for u in units]
                            for s in slots:
                                pool.add_waiter(s, tag)
                                if s.unit not in need:
                                    pool.stats["coalesced"] += 1
                            break
                    left = deadline - time.time()
                    if left <= 0:
                        raise CapacityExceeded(f"no slot became free for units {units} within the acquire timeout ({pool.describe()})")
                    self.cond.wait(min(left, 1.0))
            finally:
                self.queue.remove(tag)
                self.cond.notify_all()
            for ticket, unit in pool.session_tickets(sess.id):       # this session's prefetch reservations end here: used or stale
                pool.drop_ticket(ticket, used=unit in units)
            try:
                while any(s.state in (State.RESERVED, State.FILLING) for s in slots):
                    left = deadline - time.time()
                    if left <= 0:
                        raise CapacityExceeded(f"the transfer of units {units} did not finish within the acquire timeout")
                    self.cond.wait(min(left, 1.0))
                bad = [s.failed for s in slots if s.failed is not None]
                if bad:
                    raise BackendUnavailable(f"materialization failed: {bad[0]}")
                self._check_alive()                                  # a peer lost during the transfer: its bytes are not handed out
            except BaseException:
                for s in slots:
                    pool.drop_waiter(s, tag)
                self.cond.notify_all()
                raise
            out = []
            for s in slots:
                lease = uuid.uuid4().hex
                pool.attach(s, lease, sess.id, tag)
                out.append({"lease": lease, "slot": s.index, "generation": s.generation, "unit": s.unit})
            return out

    def _prefetch(self, sess: Session, unit: str) -> str | None:
        """Advisory: prepare a unit. Never blocks; with other sessions attached it never takes the last free slot (their demand comes
        first, and demand can also take back a generation that only prefetch holds). A dropped hint returns None."""
        pool = self.pool
        if unit not in self.manifest.units:
            raise ProtocolError(f"unknown unit {unit!r}")
        with self.cond:
            if self.draining or self.lost is not None:
                return None
            mine = pool.session_tickets(sess.id)
            if any(u == unit for _, u in mine):
                return next(t for t, u in mine if u == unit)
            slot = pool.live(unit)
            if slot is None:
                reserve = min(int(self.opt["demand_reserve"]), len(self.sessions) - 1)     # slots kept for other sessions' demand; a lone worker may use its second slot
                if self.queue or len(mine) >= int(self.opt["tickets_per_session"]) or len(pool.free()) <= reserve:
                    pool.stats["prefetch_dropped"] += 1
                    return None
                slot = pool.free()[0]
                self._start_fill(slot, unit)
            ticket = uuid.uuid4().hex
            pool.add_ticket(slot, ticket, sess.id)
            return ticket

    # ---------------------------------------------------------------------------------------- status, integrity, shutdown
    def status(self) -> dict:
        st = {"pid": os.getpid(), "rank": self.rank, "owners": self.n, "mode": self.mode, "device": self.device, "device_identity": self.backend.identity(self.device),
              "backend": self.backend.name, "cohort": self.cohort, "incarnation": self.incarnation, "checkpoint": self.manifest.identity,
              "source_range": [self.lo, self.hi], "source_bytes": self.hi - self.lo, "sessions": len(self.sessions), "draining": self.draining, "lost": self.lost,
              "uptime": time.time() - self.started, **self.stats}
        if self.pool is not None:
            st["slot_bytes"] = self.cfg["slot_bytes"]
            st["pool"] = self.pool.describe()
        return st

    def verify(self, full: bool = False) -> dict:
        """Recompute the checksum of the source range (and, with full, of every whole tensor in it against the manifest)."""
        now = checksum_tensor(self.arena, self.lo)
        bad = []
        if full:
            for spec in self.manifest.tensors.values():
                if spec.offset >= self.lo and spec.offset + spec.nbytes <= self.hi:
                    if checksum_tensor(self.arena[spec.offset - self.lo:spec.offset - self.lo + spec.nbytes]) != spec.checksum:
                        bad.append(spec.name)
        return {"intact": now == self.load_checksum and not bad, "checksum": now, "load_checksum": self.load_checksum, "changed_tensors": bad}

    def _release_peers(self) -> dict:
        """Coordinated shutdown, phase one: take no new work, let transfers in flight finish, then drop every mapping of the other
        owners' memory. The service runs this on every owner and waits for all answers before any owner frees its source: a producer
        must not exit while a consumer still maps its allocation."""
        import gc
        with self.cond:
            self.releasing = True
            self.draining = True
            self.cond.notify_all()
        if self.streaming:
            self.executor.shutdown(wait=True)                        # no transfer is reading a peer any more
        self.backend.sync(self.device)
        for rank in [r for r in self.sources if r != self.rank]:
            src = self.sources.pop(rank)
            if src.is_cuda:
                torch.cuda.synchronize(src.device)
            del src
        gc.collect()
        if torch.cuda.is_available() and self.backend.name == "cuda_ipc":
            torch.cuda.ipc_collect()
        return {"ok": True, "released": True}

    def _stop(self, drain_timeout: float, force: bool) -> dict:
        """Refuse new work, wait for sessions to end, then free. Without force, a session that will not end keeps the owner alive."""
        with self.cond:
            self.draining = True
            self.cond.notify_all()
            deadline = time.time() + drain_timeout
            while self.sessions and time.time() < deadline:
                self.cond.wait(0.1)
            left = len(self.sessions)
            if left and not force:
                self.draining = False
                return {"ok": True, "stopped": False, "sessions": left, "message": "sessions are still attached; stop again with force to invalidate them"}
        self.stopped.set()
        return {"ok": True, "stopped": True, "sessions": left}


def run_owner(manifest_json: str, source, cfg: dict, pipe) -> None:
    """Entry point of a spawned owner process: load, serve, report readiness or the startup error through the pipe."""
    try:
        import signal
        owner = Owner(Manifest.from_json(manifest_json), source, cfg)
        signal.signal(signal.SIGTERM, lambda *_: owner.stopped.set())   # terminate = stop serving and free the allocations
        signal.signal(signal.SIGINT, signal.SIG_IGN)                    # the service decides; a terminal interrupt reaches the service
        owner.load()
        owner.serve(ready=lambda status: pipe.send(("ready", status)))
    except BaseException as e:
        traceback.print_exc()
        try:
            pipe.send(("error", f"{type(e).__name__}: {e}"))
        except Exception:
            pass
        raise SystemExit(1)
