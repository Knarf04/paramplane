"""An owner: one process on one device that holds checkpoint bytes and serves local workers (DESIGN.md §3, §4, §8, §9, §17).

Resident owner (shared_resident, replicated): holds the whole arena; a worker maps it once in `hello`. No per-layer traffic.
Sharded owner (sharded_stream): holds its part of a source layout (per-parameter shards, or a byte range of the arena); maps its
peers' source buffers once at start (one-sided: a peer does nothing per request); materializes whole units for its local workers
into a bounded pool of slots, coalescing equal requests, with optional prefetch.

Delivery of a materialization
  sync    the first version's path, kept for comparison: a fill is published READY only after the device finished the copies, and a
          worker reports release only after its own device work finished.
  event   asynchronous. A fill is a set of copies submitted to transfer streams plus an interprocess ready event recorded after
          them; the generation is published as soon as that record call is issued, and every consumer orders its compute stream
          after the event. A release carries the reader's completion event. Nothing on the request path synchronizes the device.
          The next overwrite of a slot is ordered after everything that may still touch it:
            * this owner's own events (the slot's previous transfer, also a cancelled one) on the device, by the transfer streams;
            * the readers' completion events by this process's scheduler thread, which submits the overwrite only once it has
              observed them complete. A device stream of this owner never waits on an event of another process: such a wait
              would never end if that process died first, and would then stall every later reader of the slot.

The owner must outlive its sessions. It never writes its source bytes after loading.
"""
from __future__ import annotations

import os
import threading
import time
import traceback
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Listener

import torch

from . import protocol
from .backends import backend_for, transport_for
from .diagnostics import checksum_tensor, percentiles
from .errors import (BackendUnavailable, CapacityExceeded, IdentityMismatch, OwnerLost, ParamPlaneError, ProtocolError, StaleGeneration)
from .layout import Piece, build_layout
from .lifecycle import Dep, Pool, State
from .manifest import Manifest


class Session:
    def __init__(self, sid: str, pid: int | None, worker: str | None):
        self.id, self.pid, self.worker = sid, pid, worker
        self.responses: dict[int, dict] = {}
        self.closed = False
        self.acks: list[str] = []                                    # completion events of this session the owner no longer needs
        self.stats = {"acquires": 0, "units": 0, "wait_seconds": 0.0}


class Fill:
    """A reserved generation whose transfer has not been submitted yet (event delivery)."""

    __slots__ = ("slot", "generation", "unit", "deps", "created", "speculative")

    def __init__(self, slot: int, generation: int, unit: str, deps: list, speculative: bool):
        self.slot, self.generation, self.unit, self.deps, self.created, self.speculative = slot, generation, unit, deps, time.time(), speculative


class Owner:
    def __init__(self, manifest: Manifest, source, cfg: dict):
        """cfg: mode, rank, n_owners, device, slots, slot_bytes, endpoint, cohort, key, options; sharded: layout {kind, params,
        identity}, delivery, transport."""
        self.manifest, self.source, self.cfg = manifest, source, cfg
        self.mode, self.rank, self.n = cfg["mode"], cfg["rank"], cfg["n_owners"]
        self.device = cfg["device"]
        self.backend = backend_for(self.device)
        self.cohort, self.key, self.endpoint = cfg["cohort"], cfg["key"], cfg["endpoint"]
        self.opt = {"acquire_timeout": 120.0, "fill_delay": 0.0, "stall_ops": 0, "transfer_threads": 1, "demand_reserve": 1, "tickets_per_session": 2,
                    "credits_per_session": None, "starvation_wait": 0.25, "trace": False, **cfg.get("options", {})}
        self.incarnation = uuid.uuid4().hex
        self.streaming = self.mode == "sharded_stream"
        self.layout = None
        self.delivery = None
        self.transport = None
        self.range: tuple[int, int] | None = (0, manifest.total_bytes)
        self.size = manifest.total_bytes
        if self.streaming:
            lay = cfg["layout"]
            self.layout = build_layout(manifest, lay["kind"], self.n, **lay.get("params", {}))
            if self.layout.identity != lay["identity"]:
                raise IdentityMismatch(f"owner {self.rank}: the source layout built here is not the one the service planned")
            self.delivery = cfg.get("delivery", "event")
            self.transport = transport_for(cfg.get("transport", "peer"), self.backend, self.device, self.rank, self.n)
            self.range = tuple(self.layout.ranges[self.rank]) if self.layout.ranges is not None else None
            self.size = self.layout.owner_bytes[self.rank]
        self.events = self.streaming and self.delivery == "event"
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.sessions: dict[str, Session] = {}
        self.queue: list[str] = []
        self.queued_at: dict[str, float] = {}
        self.draining = False
        self.lost: str | None = None                                 # set when a peer owner is gone: this owner's cohort is invalid
        self.releasing = False                                       # coordinated shutdown has begun: peers closing is expected
        self.peer_channels: list = []
        self.stopped = threading.Event()
        self.pool = Pool(cfg["slots"]) if self.streaming else None
        self.slot_bufs: list[torch.Tensor] = []
        self.stage_bufs: list = []
        self.piece_checks: dict[str, tuple[int, int]] = {}
        self.stats = {"sessions_total": 0, "bytes_transferred": 0, "peer_bytes": 0, "fill_seconds": 0.0, "quarantined_slots": 0, "device_syncs": 0,
                      "transfers": 0, "copies": 0, "published_pending": 0, "published_complete": 0, "starvation_holds": 0, "credit_refusals": 0,
                      "deferred_fills": 0, "deferred_seconds": 0.0}
        self.bytes_from = [0] * self.n
        self.waits: deque = deque(maxlen=200000)                     # parameter-wait latency samples of demand requests (seconds)
        self.transfer_times: deque = deque(maxlen=200000)
        self.session_stats: dict[str, dict] = {}
        self.trace: deque = deque(maxlen=400000)
        # event delivery: the scheduler ("pump") thread's work
        self.fills: list[Fill] = []                                  # reserved generations waiting for their readers' completion events
        self.watch: list[dict] = []                                  # published generations whose transfer has not been observed complete
        self.graveyard: list = []                                    # this owner's events, kept until complete
        self.pump_wake = threading.Event()
        self.pump_thread: threading.Thread | None = None
        self.loaded = threading.Event()                              # the source is in place: it may be published to peers
        self.ready = False
        self.started = time.time()

    def _sync(self) -> None:
        """Device-wide synchronization. Startup, integrity checks, the synchronous comparison mode and shutdown only."""
        self.stats["device_syncs"] += 1
        self.backend.sync(self.device)

    # ---------------------------------------------------------------------------------------- loading
    def load(self) -> None:
        """Read this owner's part of the checkpoint into device storage, one tensor at a time, and check every whole tensor against
        the manifest (also when only a part of it is stored here: otherwise a checkpoint that changed after the manifest was built
        would pass wherever a tensor is split between owners)."""
        arena = self.transport.alloc_source(self.size) if self.streaming else self.backend.alloc(self.size, self.device)
        if self.size:
            arena.zero_()                                            # padding between tensors is zero
        if self.streaming:
            items = self.layout.owner_pieces(self.rank)
        else:
            items = [(spec, Piece(0, 0, spec.nbytes, spec.offset)) for spec in sorted(self.manifest.tensors.values(), key=lambda s: s.offset) if spec.nbytes]
        for spec, piece in items:
            t = self.source.read(spec.name)
            if str(t.dtype).removeprefix("torch.") != spec.dtype or tuple(t.shape) != spec.shape:
                raise IdentityMismatch(f"{spec.name}: the checkpoint now holds {t.dtype}{tuple(t.shape)}, the manifest {spec.dtype}{spec.shape}")
            raw = t.detach().contiguous().reshape(-1).view(torch.uint8)
            dst = arena[piece.local:piece.local + piece.nbytes]
            if piece.nbytes == spec.nbytes:
                dst.copy_(raw)
                got = checksum_tensor(dst)
                self.piece_checks[spec.name] = got
            else:
                whole = raw.to(arena.device)                         # transient: the whole tensor, to check it; only the piece is kept
                got = checksum_tensor(whole)
                dst.copy_(whole[piece.start:piece.start + piece.nbytes])
                del whole
                self.piece_checks[spec.name] = checksum_tensor(dst, piece.start)
            if got != spec.checksum:
                raise IdentityMismatch(f"{spec.name}: the checkpoint's bytes do not carry the manifest's checksum (the checkpoint changed after the manifest was built?)")
        self._sync()
        self.arena = arena
        self.load_checksum = checksum_tensor(arena, self.range[0] if self.range is not None else 0)
        self.source = None                                           # no host copy is kept
        if self.streaming:
            self.transport.attach_local(arena)
            self.slot_bufs = [self.backend.alloc(self.cfg["slot_bytes"], self.device) for _ in range(self.cfg["slots"])]
            # packed layout: a staging buffer per slot (never mapped by a worker), where the transfers land before the copy-out
            self.stage_bufs = [self.backend.alloc(self.cfg["staging_bytes"], self.device) if self.cfg.get("staging_bytes") else None for _ in range(self.cfg["slots"])]
            self.executor = ThreadPoolExecutor(max_workers=int(self.opt["transfer_threads"]), thread_name_prefix="paramplane-transfer")
            if self.events:
                self.pump_thread = threading.Thread(target=self._pump, daemon=True, name="paramplane-pump")
                self.pump_thread.start()
        self.loaded.set()

    def _peer_channel(self, rank: int, timeout: float = 600.0):
        """A control connection to another owner, waiting until it listens."""
        path = protocol.owner_socket(self.endpoint, rank, self.n)
        deadline = time.time() + timeout
        while True:
            try:
                return protocol.Channel(path, self.key, self.cohort, timeout=600.0)
            except OwnerLost:
                if self.stopped.is_set():
                    raise BackendUnavailable(f"owner {self.rank}: stopped while waiting for peer owner {rank}")
                if time.time() > deadline:
                    raise BackendUnavailable(f"owner {self.rank}: peer owner {rank} did not come up at {path}")
                time.sleep(0.1)

    def prepare(self) -> None:
        """Joint initialization of the owners' transfer backend, before loading (a no-op for peer mappings; for NVSHMEM the
        launcher-free bootstrap: every owner obtains the job's id from owner 0 and joins)."""
        if not self.streaming or not self.transport.collective_setup:
            return

        def ask_rank0():
            ch = self._peer_channel(0)
            try:
                return ch.ask("transport_bootstrap", rank=self.rank)["token"]
            finally:
                ch.close()
        self.transport.bootstrap(ask_rank0, self.layout.owner_bytes)

    def connect_peers(self, timeout: float = 600.0) -> None:
        """Map every peer's published source buffer (sharded mode). After this no peer takes part in a request."""
        for rank in range(self.n):
            if rank == self.rank:
                continue
            ch = self._peer_channel(rank, timeout)
            try:
                r = ch.ask("peer_source", rank=self.rank)
            except BaseException:
                ch.close()
                raise
            self.peer_channels.append(ch)                            # kept open: its end is how this owner learns that the peer is gone
            threading.Thread(target=self._watch_peer, args=(rank, ch), daemon=True, name=f"paramplane-peer-{rank}").start()
            if r["layout"] != self.layout.identity or r["identity"] != self.manifest.identity or r["rank"] != rank:
                raise IdentityMismatch(f"peer owner {rank} serves another layout or checkpoint")
            published = self.transport.attach_peer(rank, r["handle"])
            if published != self.layout.owner_bytes[rank]:
                raise IdentityMismatch(f"peer owner {rank} published {published} bytes; its part of the layout has {self.layout.owner_bytes[rank]}")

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
    def open(self) -> None:
        """Start listening. Peers may ask for the transfer backend's bootstrap and (once loaded) for the source; sessions are
        accepted only when the owner is ready."""
        path = protocol.owner_socket(self.endpoint, self.rank, self.n)
        if os.path.exists(path):
            os.remove(path)
        old = os.umask(0o177)
        try:
            self.listener = Listener(path, family="AF_UNIX", authkey=self.key, backlog=128)
        finally:
            os.umask(old)
        threading.Thread(target=self._accept_loop, daemon=True, name="paramplane-accept").start()

    def serve(self, ready=None) -> None:
        path = protocol.owner_socket(self.endpoint, self.rank, self.n)
        listener = self.listener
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
        self.pump_wake.set()
        if self.pump_thread is not None:                             # it calls into CUDA: it must have ended before this process tears down
            self.pump_thread.join(timeout=30)
        if self.streaming:
            self.executor.shutdown(wait=True)                        # no transfer is left writing a slot (a second shutdown is a no-op)
            self.transport.drain()
        self._sync()
        with self.cond:
            self._drop_events()
        if self.streaming:
            self.transport.close()
        self.slot_bufs = []
        self.stage_bufs = []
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
                            if sess.acks:
                                with self.lock:
                                    resp["acks"], sess.acks = sess.acks, []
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
            self.session_stats[f"{sess.worker}:{sess.id[:8]}"] = dict(sess.stats)
            while len(self.session_stats) > 256:
                self.session_stats.pop(next(iter(self.session_stats)))
            if self.pool is not None:
                gone = True
                if not sess.closed:
                    deadline = time.time() + 2.0                     # the connection dropped: reclaim only when the process is verified gone
                    while protocol.pid_alive(pid) and time.time() < deadline:
                        self.cond.wait(0.05)
                    gone = not protocol.pid_alive(pid)
                    if not gone:
                        self.stats["quarantined_slots"] += len(self.pool.quarantine_session(sess.id))
                self.pool.end_session(sess.id)
                self._forget_session(sess.id, proven=gone, cleanup=not sess.closed)
            self.cond.notify_all()

    def _forget_session(self, sid: str, proven: bool, cleanup: bool) -> None:
        """Called with the lock held, when a session has ended. Its completion events are no longer valid objects to wait on.
        proven: the session's device work is known to be over (it said so after synchronizing, or its process is gone): the events
        are simply dropped. Otherwise every slot that still depends on an unfinished event of it is quarantined."""
        be = self.backend
        for slot in self.pool.slots:
            mine = [d for d in slot.deps if d.session == sid]
            if not mine:
                continue
            if not proven and slot.state != State.QUARANTINED and any(not (d.acked or be.event_done(d.event)) for d in mine):
                self.pool.quarantine_slot(slot)
                self.stats["quarantined_slots"] += 1
            slot.deps = [d for d in slot.deps if d.session != sid]
            for d in mine:
                if cleanup and d.handle is not None:
                    be.event_forget(d.handle)
        for f in list(self.fills):
            mine = [d for d in f.deps if d.session == sid]
            if not mine:
                continue
            slot = self.pool.slots[f.slot]
            if not proven and any(not (d.acked or be.event_done(d.event)) for d in mine):
                self.fills.remove(f)                                 # the slot it was going to overwrite may still be read: the fill never happens
                if slot.generation == f.generation and slot.state == State.FILLING:
                    self.pool.finish_fill(slot, f.generation, "the slot was quarantined: a reader's completion is unknown")
                self.pool.quarantine_slot(slot)
                self.stats["quarantined_slots"] += 1
            f.deps = [d for d in f.deps if d.session != sid]
            for d in mine:
                if cleanup and d.handle is not None:
                    be.event_forget(d.handle)
        self.pump_wake.set()

    def _drop_events(self) -> None:
        """Shutdown: every event reference this owner holds is released (the device has been synchronized)."""
        if self.pool is None:
            return
        for slot in self.pool.slots:
            for d in slot.deps:
                if d.session is None:
                    self.backend.event_free(d.event)
            slot.deps = []
            slot.ready = None
        for ev in self.graveyard:
            self.backend.event_free(ev)
        self.graveyard, self.watch, self.fills = [], [], []

    # ---------------------------------------------------------------------------------------- requests
    def _hello(self, msg: dict, pid: int | None):
        self._check_alive()
        if not self.ready:
            raise OwnerLost("the owner is still starting")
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
                "device_identity": self.backend.identity(self.device), "source_range": self.range, "load_checksum": self.load_checksum, "pid": os.getpid()}
        if self.streaming:
            resp["slots"] = [self.backend.export(b) for b in self.slot_bufs]
            resp["slot_bytes"] = self.cfg["slot_bytes"]
            resp["delivery"] = self.delivery
            resp["layout"] = {"kind": self.layout.kind, "identity": self.layout.identity, "params": self.layout.params}
        else:
            resp["arena"] = self.backend.export(self.arena)
        return sess, resp

    def _dispatch(self, op: str, msg: dict, sess: Session | None) -> dict:
        if op == "status":
            st = self.status()
            if msg.get("reset"):                                     # start a new measurement window: the samples, not the counters
                with self.lock:
                    self.waits.clear()
                    self.transfer_times.clear()
                    self.session_stats.clear()
            return {"ok": True, "status": st}
        if op == "verify":
            return {"ok": True, **self.verify(full=bool(msg.get("full")))}
        if op == "trace":
            with self.lock:
                out = list(self.trace)
                if msg.get("clear", True):
                    self.trace.clear()
            return {"ok": True, "trace": out, "clock": time.time()}
        if op == "transport_bootstrap":
            if not self.streaming or self.rank != 0:
                raise ProtocolError("only owner 0 of a sharded cohort hands out the transfer backend's bootstrap")
            return {"ok": True, "token": self.transport.bootstrap_token()}
        if op == "peer_source":
            self._check_alive()
            if not self.streaming:
                raise ProtocolError("a resident owner has no peers")
            if not self.loaded.wait(3600.0):
                raise OwnerLost("the owner did not finish loading")
            return {"ok": True, "handle": self.transport.publish(self.arena), "rank": self.rank, "layout": self.layout.identity, "identity": self.manifest.identity}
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
            if msg.get("release"):                                   # leases of the previous block, released in the same message
                self._release(sess, msg["release"])
            resp = {"ok": True, "leases": self._acquire(sess, list(msg["units"]), f"{sess.id}:{msg['req']}", msg.get("wait"))}
            if msg.get("hint") is not None:
                resp["ticket"] = self._prefetch(sess, msg["hint"])
            return resp
        if op == "release":
            self._release(sess, msg)
            return {"ok": True}
        if op == "prefetch":
            return {"ok": True, "ticket": self._prefetch(sess, msg["unit"])}
        if op == "cancel":
            with self.cond:
                self.pool.drop_ticket(msg["ticket"])
                self.cond.notify_all()
            return {"ok": True}
        raise ProtocolError(f"unknown request {op!r}")

    def _release(self, sess: Session, msg: dict) -> None:
        """msg: leases, and with event delivery `done` = {"id", "handle"}: the completion event the reader recorded after its last
        use of them. Without `done` the reader states that its device work has already finished."""
        done = msg.get("done")
        with self.cond:
            dep = None
            if done is not None:
                if not self.events:
                    raise ProtocolError("a completion event was sent to an owner with synchronous delivery")
                dep = Dep(self.backend.event_import(done["handle"], self.device), sess.id, (done["id"],), done["handle"])
            kept = False
            try:
                for lease in msg["leases"]:
                    self.pool.release(lease, sess.id, dep)
            finally:
                if dep is not None:
                    kept = any(d is dep for s in self.pool.slots for d in s.deps)
                    if not kept:                                     # nothing depends on it (repeated or stale release): the reader may drop it
                        dep.acked = True
                        sess.acks.append(done["id"])
                self.cond.notify_all()
        if dep is not None and kept:
            self.pump_wake.set()

    # ---------------------------------------------------------------------------------------- streaming
    def _start_fill(self, slot, unit: str, speculative: bool = False) -> None:
        """Called with the lock held. Reserves the generation; the transfer is submitted by a transfer thread (synchronous delivery)
        or by the scheduler thread as soon as the slot's previous readers have completed (event delivery)."""
        self.pool.reserve(slot, unit)
        gen = self.pool.begin_fill(slot)
        if self.events:
            self.fills.append(Fill(slot.index, gen, unit, self.pool.take_deps(slot), speculative))
            self.pump_wake.set()
        else:
            self.executor.submit(self._fill_sync, slot.index, gen, unit)

    def _account(self, unit: str) -> tuple[int, int]:
        moved = remote = 0
        copies = self.layout.unit_copies(unit)
        for c in copies:
            moved += c.payload
            self.bytes_from[c.rank] += c.payload
            remote += c.payload if c.rank != self.rank else 0
        self.stats["bytes_transferred"] += moved
        self.stats["peer_bytes"] += remote
        self.stats["transfers"] += 1
        self.stats["copies"] += len(copies)
        return moved, remote

    def _fill_sync(self, index: int, generation: int, unit: str) -> None:
        """Transfer thread, synchronous delivery: reconstruct one unit in a slot and wait until the device has finished."""
        err = None
        t0 = time.time()
        try:
            if self.opt["fill_delay"]:
                time.sleep(float(self.opt["fill_delay"]))
            if self.lost is not None:
                raise OwnerLost(self.lost)
            token = self.transport.materialize(index, self.slot_bufs[index], self.layout.unit_copies(unit), stage=self.stage_bufs[index], split=self.layout.staging(unit))
            self.stats["device_syncs"] += 1
            self.transport.drain()                                   # readiness: the slot's bytes are final on this device
            self.backend.event_free(token)
        except Exception as e:                                       # reported to the waiting requests; the slot is retired
            traceback.print_exc()
            err = f"{type(e).__name__}: {e}"
        with self.cond:
            if err is None:
                self._account(unit)
            dt = time.time() - t0
            self.stats["fill_seconds"] += dt
            self.transfer_times.append(dt)
            if self.opt["trace"]:
                self.trace.append({"kind": "transfer", "unit": unit, "slot": index, "generation": generation, "start": t0, "end": t0 + dt})
            self.pool.finish_fill(self.pool.slots[index], generation, err)
            self.cond.notify_all()

    def _submit(self, f: Fill) -> None:
        """Scheduler thread, event delivery: enqueue the copies behind this owner's own pending events for the slot, record the ready
        event, then publish. Nothing here waits for the device."""
        be = self.backend
        err = ready = handle = None
        t0 = time.time()
        own = [d.event for d in f.deps]                              # only this owner's events are left in f.deps here
        try:
            if self.lost is not None:
                raise OwnerLost(self.lost)
            stall = float(self.opt["fill_delay"]) if be.name == "cpu" else float(self.opt["stall_ops"])
            try:
                ready = self.transport.materialize(f.slot, self.slot_bufs[f.slot], self.layout.unit_copies(f.unit), after=own, stall=stall,
                                                   stage=self.stage_bufs[f.slot], split=self.layout.staging(f.unit))
            except BaseException:
                ready = self.transport.barrier(f.slot)               # whatever was enqueued still owns the slot until it completes
                raise
            handle = be.event_export(ready)                          # after the record call: the publication invariant
        except Exception as e:
            traceback.print_exc()
            err = f"{type(e).__name__}: {e}"
        with self.cond:
            slot = self.pool.slots[f.slot]
            self.graveyard.extend(own)
            if slot.generation != f.generation or slot.state != State.FILLING:      # quarantined meanwhile
                if ready is not None:
                    self.graveyard.append(ready)
                self.cond.notify_all()
                return
            if err is None:
                self._account(f.unit)
            self.stats["deferred_seconds"] += t0 - f.created
            self.pool.finish_fill(slot, f.generation, err, ready, handle)
            if ready is not None:
                self.watch.append({"event": ready, "unit": f.unit, "slot": f.slot, "generation": f.generation, "submit": t0, "requests": [], "speculative": f.speculative, "used": False})
            self.cond.notify_all()

    def _pump(self) -> None:
        """Scheduler thread of event delivery. It never blocks on the device: it polls completion (a non-blocking query) of
          * the completion events of readers that a reserved generation waits for, and submits the transfer when all are complete;
          * published ready events, to measure transfer and parameter-wait times;
          * events this owner no longer needs, to release them only after they completed."""
        be = self.backend
        idle = 0
        while not self.stopped.is_set():
            self.pump_wake.clear()
            if not (self.fills or self.watch or self.graveyard or self._pending_deps()):
                self.pump_wake.wait(0.5)
                idle = 0
                continue
            progressed = False
            ready_fills: list[Fill] = []
            with self.cond:
                now = time.time()
                for f in list(self.fills):
                    slot = self.pool.slots[f.slot]
                    if not slot.interest():                          # cancelled before its transfer was submitted: nothing is transferred
                        self.fills.remove(f)
                        slot.deps = f.deps + slot.deps               # what the slot still waits for stays with the slot
                        self.pool.finish_fill(slot, f.generation)
                        progressed = True
                        continue
                    keep = []
                    for d in f.deps:
                        if d.session is not None and (d.acked or be.event_done(d.event)):
                            self._ack(d)
                        else:
                            keep.append(d)
                    f.deps = keep
                    if all(d.session is None for d in f.deps):
                        self.fills.remove(f)
                        ready_fills.append(f)
                        if now - f.created > 2e-4:
                            self.stats["deferred_fills"] += 1
                for slot in self.pool.slots:                         # a free slot becomes "clean" when nothing foreign is pending on it
                    if slot.deps and any(d.session is not None for d in slot.deps):
                        keep = []
                        for d in slot.deps:
                            if d.session is not None and (d.acked or be.event_done(d.event)):
                                self._ack(d)
                                progressed = True
                            else:
                                keep.append(d)
                        slot.deps = keep
                if progressed:
                    self.cond.notify_all()
            for f in ready_fills:
                self._submit(f)
                progressed = True
            if self.watch or self.graveyard:
                with self.cond:
                    now = time.time()
                    for w in list(self.watch):
                        if be.event_done(w["event"]):
                            self.watch.remove(w)
                            dt = now - w["submit"]
                            self.stats["fill_seconds"] += dt
                            self.transfer_times.append(dt)
                            for t_req, sess in w["requests"]:
                                self._wait_sample(sess, now - t_req)
                            slot = self.pool.slots[w["slot"]]
                            if not w["used"] and (slot.generation != w["generation"] or slot.state == State.FREE):
                                self.pool.stats["cancelled_fills"] += 1          # cancelled in flight: the transfer still ran to completion first
                            if self.opt["trace"]:
                                self.trace.append({"kind": "transfer", "unit": w["unit"], "slot": w["slot"], "generation": w["generation"], "start": w["submit"], "end": now,
                                                   "speculative": w["speculative"]})
                            progressed = True
                    live = {id(s.ready) for s in self.pool.slots if s.ready is not None} | {id(d.event) for s in self.pool.slots for d in s.deps} \
                        | {id(d.event) for f in self.fills for d in f.deps}
                    for ev in list(self.graveyard):
                        if id(ev) not in live and be.event_done(ev):
                            self.graveyard.remove(ev)
                            be.event_free(ev)
            if progressed:
                idle = 0
            else:
                idle += 1
                time.sleep(0 if idle < 50 else 5e-5 if idle < 2000 else 5e-4)

    def _pending_deps(self) -> bool:
        return any(d.session is not None for s in self.pool.slots for d in s.deps)

    def _ack(self, d: Dep) -> None:
        """Called with the lock held: a reader's completion event has been observed complete; this owner drops it and tells the
        reader (in the next answer to its session) that it may destroy it."""
        if d.acked:
            return
        d.acked = True
        sess = self.sessions.get(d.session)
        if sess is not None:
            sess.acks.extend(d.leases)
        d.event = None

    def _wait_sample(self, sess: Session | None, seconds: float) -> None:
        self.waits.append(seconds)
        if sess is not None:
            sess.stats["wait_seconds"] += seconds

    def _clean(self, slot) -> bool:
        """Called with the lock held: nothing is pending on a free slot (its next transfer could start at once)."""
        be = self.backend
        return all(d.acked or be.event_done(d.event) for d in slot.deps)

    def _in_flight(self, slot) -> bool:
        """Called with the lock held: a transfer of this owner into the slot (a cancelled one) has not completed yet."""
        be = self.backend
        return any(d.session is None and not be.event_done(d.event) for d in slot.deps)

    def _free(self) -> list:
        """Free slots, the ones whose previous transfer and readers have completed first."""
        free = self.pool.free()
        if self.events and len(free) > 1:
            free.sort(key=lambda s: (self._in_flight(s), not self._clean(s)))
        return free

    def _acquire(self, sess: Session, units: list[str], tag: str, timeout: float | None) -> list[dict]:
        """Atomic reservation of a working set, then leases on the generations. Blocks at most `timeout` seconds. With event
        delivery a lease is granted as soon as the transfer has been submitted; it names the ready event the reader must wait on."""
        pool = self.pool
        t_req = time.time()
        units = list(dict.fromkeys(units))
        for u in units:
            if u not in self.manifest.units:
                raise ProtocolError(f"unknown unit {u!r}")
        held = sum(1 for (_, _, s) in pool.leases.values() if s == sess.id)
        credits = len(pool.slots) if self.opt["credits_per_session"] is None else min(int(self.opt["credits_per_session"]), len(pool.slots))
        if len(units) + held > credits:
            self.stats["credit_refusals"] += 1
            raise CapacityExceeded(f"a working set of {len(units)} units plus {held} held leases exceeds this session's {credits} credits ({len(pool.slots)} slots); "
                                   "release held units first or request the whole set with use_many")
        deadline = t_req + float(self.opt["acquire_timeout"] if timeout is None else timeout)
        starve = float(self.opt["starvation_wait"])
        with self.cond:
            self.queue.append(tag)
            self.queued_at[tag] = t_req
            held_back = False
            try:
                while True:
                    self._check_alive()
                    need = [u for u in units if pool.live(u) is None]
                    first = self.queue[0] == tag
                    # Coalesced requests pass without a new slot. Starvation protection: when an older request has waited for a slot
                    # longer than `starvation_wait`, newer requests no longer join live generations ahead of it (a unit that is
                    # re-requested without pause would otherwise keep its slot forever).
                    starving = not first and not held and time.time() - self.queued_at[self.queue[0]] > starve   # a session that holds leases is never held back: it must be able to finish
                    if (not need and not starving) or first:
                        if len(pool.free()) < len(need):
                            for s in pool.speculative():             # demand takes back generations that only prefetch holds
                                if s.unit not in units:
                                    for t in list(s.tickets):
                                        pool.drop_ticket(t)
                        free = self._free()
                        if len(free) >= len(need):
                            for u, s in zip(need, free):
                                self._start_fill(s, u)
                            slots = [pool.live(u) for u in units]
                            for s in slots:
                                pool.add_waiter(s, tag)
                                if s.unit not in need:
                                    pool.stats["coalesced"] += 1
                            break
                    elif not need and starving and not held_back:
                        held_back = True
                        self.stats["starvation_holds"] += 1
                    left = deadline - time.time()
                    if left <= 0:
                        raise CapacityExceeded(f"no slot became free for units {units} within the acquire timeout ({pool.describe()})")
                    self.cond.wait(min(left, 1.0 if not self.queue or self.queue[0] == tag else max(starve, 0.01)))
            finally:
                self.queue.remove(tag)
                self.queued_at.pop(tag, None)
                self.cond.notify_all()
            for ticket, unit in pool.session_tickets(sess.id):       # this session's prefetch reservations end here: used or stale
                pool.drop_ticket(ticket, used=unit in units)
            try:
                while any(s.state in (State.RESERVED, State.FILLING) for s in slots):
                    left = deadline - time.time()
                    if left <= 0:
                        raise CapacityExceeded(f"the transfer of units {units} did not start within the acquire timeout (a previous reader of the slot has not completed)"
                                               if self.events else f"the transfer of units {units} did not finish within the acquire timeout")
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
            now = time.time()
            pending = False
            for s in slots:
                lease = uuid.uuid4().hex
                pool.attach(s, lease, sess.id, tag)
                d = {"lease": lease, "slot": s.index, "generation": s.generation, "unit": s.unit}
                if self.events:
                    d["ready"] = s.ready_handle
                    w = next((w for w in self.watch if w["event"] is s.ready), None)
                    if w is not None:
                        w["used"] = True
                    if w is not None and not self.backend.event_done(s.ready):
                        w["requests"].append((t_req, sess))          # the wait ends when the transfer is observed complete
                        pending = True
                out.append(d)
            if self.events:
                self.stats["published_pending" if pending else "published_complete"] += 1
            if not pending:
                self._wait_sample(sess, now - t_req)
            sess.stats["acquires"] += 1
            sess.stats["units"] += len(units)
            if self.opt["trace"]:
                self.trace.append({"kind": "acquire", "worker": sess.worker, "units": units, "start": t_req, "end": now, "pending": pending})
            return out

    def _prefetch(self, sess: Session, unit: str) -> str | None:
        """Advisory: prepare a unit. Never blocks; with other sessions attached it never takes the last free slot (their demand comes
        first, and demand can also take back a generation that only prefetch holds). With event delivery a hint may reserve a slot
        whose previous reader has not completed (its transfer starts when that reader completes, and costs nothing if cancelled
        before), but never a slot with a cancelled transfer still in flight: speculation cannot queue transfers behind transfers.
        A dropped hint returns None."""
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
                free = self._free()
                if self.queue or len(mine) >= int(self.opt["tickets_per_session"]) or len(free) <= reserve or (self.events and self._in_flight(free[0])):
                    pool.stats["prefetch_dropped"] += 1
                    return None
                slot = free[0]
                self._start_fill(slot, unit, speculative=True)
            ticket = uuid.uuid4().hex
            pool.add_ticket(slot, ticket, sess.id)
            return ticket

    # ---------------------------------------------------------------------------------------- status, integrity, shutdown
    def status(self) -> dict:
        st = {"pid": os.getpid(), "rank": self.rank, "owners": self.n, "mode": self.mode, "device": self.device, "device_identity": self.backend.identity(self.device),
              "backend": self.backend.name, "cohort": self.cohort, "incarnation": self.incarnation, "checkpoint": self.manifest.identity,
              "source_range": list(self.range) if self.range is not None else None, "source_bytes": self.size, "sessions": len(self.sessions),
              "draining": self.draining, "lost": self.lost, "uptime": time.time() - self.started, "memory": self.backend.memory(self.device), **self.stats}
        if self.pool is not None:
            with self.lock:
                st["slot_bytes"] = self.cfg["slot_bytes"]
                st["staging_bytes"] = self.cfg.get("staging_bytes", 0)
                st["pool"] = self.pool.describe()
                st["delivery"] = self.delivery
                st["layout"] = {"kind": self.layout.kind, "identity": self.layout.identity, "params": self.layout.params}
                st["transport"] = {"name": self.transport.name, **self.transport.capabilities}
                st["bytes_from"] = list(self.bytes_from)
                st["wait_seconds"] = percentiles(self.waits)
                st["transfer_seconds"] = percentiles(self.transfer_times)
                st["pending_fills"] = len(self.fills)
                st["pending_transfers"] = len(self.watch)
                st["queued"] = len(self.queue)
                st["session_stats"] = {**self.session_stats, **{f"{s.worker}:{s.id[:8]}": dict(s.stats) for s in self.sessions.values()}}
        return st

    def verify(self, full: bool = False) -> dict:
        """Recompute the checksum of the source buffer (and, with full, of every stored tensor or piece against what was checked
        at load: whole tensors against the manifest)."""
        now = checksum_tensor(self.arena, self.range[0] if self.range is not None else 0)
        bad = []
        if full:
            if self.streaming:
                items = self.layout.owner_pieces(self.rank)
            else:
                items = [(spec, Piece(0, 0, spec.nbytes, spec.offset)) for spec in self.manifest.tensors.values() if spec.nbytes]
            for spec, piece in items:
                got = checksum_tensor(self.arena[piece.local:piece.local + piece.nbytes], piece.start)
                if got != (spec.checksum if piece.nbytes == spec.nbytes else self.piece_checks[spec.name]):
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
            self.executor.shutdown(wait=True)                        # no transfer is being submitted any more
            deadline = time.time() + 30.0
            while self.fills and time.time() < deadline:             # reserved generations still waiting for a reader: they are submitted or abandoned
                time.sleep(0.01)
            with self.cond:
                for f in self.fills:
                    slot = self.pool.slots[f.slot]
                    if slot.generation == f.generation and slot.state == State.FILLING:
                        self.pool.finish_fill(slot, f.generation, "the owner is shutting down")
                self.fills = []
                self.cond.notify_all()
            self.stats["device_syncs"] += 1
            self.transport.release_peers()                           # waits for the transfers, then unmaps the peers
        self._sync()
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
        owner.open()
        owner.prepare()
        owner.load()
        owner.serve(ready=lambda status: pipe.send(("ready", status)))
    except BaseException as e:
        traceback.print_exc()
        try:
            pipe.send(("error", f"{type(e).__name__}: {e}"))
        except Exception:
            pass
        raise SystemExit(1)
