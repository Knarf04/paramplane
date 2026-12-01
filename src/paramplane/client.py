"""Client: a worker's session with the owner of its own device (DESIGN.md §6, §8, §12).

    with Client.connect(endpoint, device="cuda:0", expected_checkpoint=digest) as client:
        weights = client.resident()                      # resident modes: {name: tensor}, mapped once, no copy
        with client.use("layer.3") as w: ...             # streaming: tensors valid inside the block only
        model = client.wrap(adapter)                     # an adapter builds a private model around the shared weights

Streaming with event delivery (DESIGN.md §17.3): `use` returns as soon as the owner has submitted the transfer. The tensors are
bound at once, and the stream that is current when the block is entered waits, on the device, for the transfer's ready event, so
work enqueued on it reads the finished bytes while the host never waits. Leaving the block records a completion event on that
stream and hands it to the owner with the release; the slot is overwritten only after that event has completed. Work that reads
the weights on any other stream must be declared (`streams=[...]`): those streams also wait for readiness and are joined before the
completion event. Nothing in this path synchronizes the device.

Shared weights, private state: this object hands out weight tensors only. The mapped memory is writable at the CUDA level; nothing
here writes it, `verify()` detects a persistent change, and adapters refuse the operations that would replace or convert weights.
A worker uses the owner of its own physical device; binding weights from another device is refused.
"""
from __future__ import annotations

import os
import sys
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager

import torch

from . import precision, protocol
from .backends import backend_for
from .diagnostics import checksum_tensor, percentiles, verify_tensors, view
from .errors import IdentityMismatch, OwnerLost, ParamPlaneError, ProtocolError, StaleGeneration
from .manifest import Manifest
from .service import _key, read_cohort


class Client:
    def __init__(self):
        raise ParamPlaneError("use Client.connect(endpoint, device=...)")

    @classmethod
    def connect(cls, endpoint: str, device: str = "cuda:0", expected_checkpoint: str | None = None, timeout: float = 120.0, worker: str | None = None,
                on_owner_loss: str = "warn", trace: bool = False) -> "Client":
        """on_owner_loss (event delivery on a GPU): what the watchdog does when the owner process disappears. A stream of this
        process may then wait forever on a transfer that will never complete, so the loss is reported on stderr ("warn") or the
        process is ended with exit code 71 ("exit"); either way every later request fails with OwnerLost.
        trace: record acquire and compute intervals of every lease (see `trace_events`; it costs a polling thread)."""
        if on_owner_loss not in ("warn", "exit"):
            raise ParamPlaneError("on_owner_loss must be 'warn' or 'exit'")
        self = object.__new__(cls)
        cohort = read_cohort(endpoint)
        if expected_checkpoint is not None and cohort["checkpoint"] != expected_checkpoint:
            raise IdentityMismatch(f"the cohort serves checkpoint {cohort['checkpoint'][:16]}, expected {expected_checkpoint[:16]}")
        self.backend = backend_for(device)
        self.device = self.backend.resolve(device)
        ident = self.backend.identity(self.device)
        owners = [o for o in cohort["owners"] if o["device_identity"] == ident]
        if not owners:
            raise IdentityMismatch(f"no owner of this cohort is on {ident} ({device}); owners are on {[o['device_identity'] for o in cohort['owners']]}. "
                                   "A worker computes on the device of the owner it attaches to")
        owner = owners[0]
        self.cohort, self.owner, self.endpoint = cohort, owner, os.path.abspath(endpoint)
        self.channel = protocol.Channel(owner["socket"], _key(endpoint), cohort["cohort"], timeout=timeout)
        r = self.channel.ask("hello", expect_identity=expected_checkpoint, device_identity=ident, worker=worker or f"pid{os.getpid()}")
        if r["incarnation"] != owner["incarnation"]:
            raise IdentityMismatch("the owner at this endpoint is not the incarnation the cohort file names")
        self.channel.session = r["session"]
        self.session = r["session"]
        self.mode = r["mode"]
        self.manifest = Manifest.from_json(r["manifest"], expect_identity=cohort["checkpoint"])
        self.streaming = self.mode == "sharded_stream"
        self.delivery = r.get("delivery") if self.streaming else None
        self.layout = r.get("layout") if self.streaming else None
        self.events = self.delivery == "event"
        self.lost: str | None = None
        self._owner_pid = r.get("pid", owner["pid"])
        self._closed = False
        self._attached: list = []
        self._leases: dict[str, dict] = {}
        self._tickets: dict[str, str] = {}
        self._done: dict[str, object] = {}                           # completion events the owner has not yet acknowledged
        self._acked: set[str] = set()
        self._trace: deque | None = deque(maxlen=400000) if trace else None
        self._trace_pending: list = []
        self._tracer_thread = None
        self._tracer_stop = False
        self.acquire_times: deque = deque(maxlen=200000)
        self.stats = {"acquires": 0, "acquire_seconds": 0.0, "prefetch_sent": 0, "prefetch_dropped": 0, "device_syncs": 0, "ready_pending": 0, "attached": time.time()}
        if self.streaming:
            from .layout import build_layout
            self._layout = build_layout(self.manifest, self.layout["kind"], len(cohort["owners"]), **{k: v for k, v in self.layout["params"].items() if k == "min_shard_bytes"})
            if self._layout.identity != self.layout["identity"]:
                raise IdentityMismatch("the source layout built here is not the owner's: the slot layout would not agree")
            self._slots = [self.backend.import_(h, self.device) for h in r["slots"]]
            self._arena = None
            if self.events and self.backend.name != "cpu":
                threading.Thread(target=self._watchdog, args=(on_owner_loss,), daemon=True, name="paramplane-watchdog").start()
            if trace and self.events:
                import atexit
                self._tracer_thread = threading.Thread(target=self._tracer, daemon=True, name="paramplane-trace")
                self._tracer_thread.start()
                atexit.register(self._stop_tracer)                   # it calls into CUDA: it must not be running when the interpreter ends
        else:
            self._arena = self.backend.import_(r["arena"], self.device)
            self._load_checksum = tuple(r["load_checksum"])
            if self._arena.numel() != self.manifest.total_bytes:
                raise IdentityMismatch("the mapped arena does not have the checkpoint's size")
            self._resident = {name: view(self._arena, self.manifest.canonical(name).offset, self.manifest.canonical(name)) for name in self.manifest.names()}
        return self

    # ---- resident modes
    def resident(self) -> dict[str, torch.Tensor]:
        """{model attribute name: tensor} over the owner's memory, in the stored dtypes. Tied names are the same memory. Valid until close()."""
        self._open()
        if self.streaming:
            raise ProtocolError("this cohort streams units (sharded_stream): use client.use(unit)")
        return dict(self._resident)

    # ---- streaming
    def _owner_alive(self) -> bool:
        return self.lost is None and protocol.pid_alive(self._owner_pid)

    def _watchdog(self, action: str) -> None:
        while not self._closed:
            if not protocol.pid_alive(self._owner_pid):
                self.lost = f"the owner process {self._owner_pid} is gone; this session is invalid"
                print(f"paramplane: {self.lost}. A CUDA stream of this process (pid {os.getpid()}) may wait forever on a transfer the owner never "
                      "completed; do not synchronize the device, end the process.", file=sys.stderr, flush=True)
                if action == "exit":
                    os._exit(71)
                return
            time.sleep(0.25)

    def _tracer(self) -> None:
        """Polls the completion events of released leases (trace mode only) to timestamp the end of each lease's device work."""
        be = self.backend
        while not self._closed and not self._tracer_stop:
            if not self._trace_pending:
                time.sleep(0.001)
                continue
            for item in list(self._trace_pending):
                ev, rec = item
                try:
                    ok = be.event_done(ev)
                except Exception:
                    ok = True
                if ok:
                    rec["end"] = time.time()
                    self._trace.append(rec)
                    self._trace_pending.remove(item)
            time.sleep(5e-5)

    def _stop_tracer(self) -> None:
        self._tracer_stop = True
        t, self._tracer_thread = self._tracer_thread, None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=5)

    def trace_events(self, clear: bool = True) -> list[dict]:
        """Recorded intervals (trace=True): {"kind": "acquire", units, start, end} for each request and {"kind": "compute", units,
        released, end} for each lease set: `released` is when the block was left, `end` when its device work was observed complete."""
        out = list(self._trace or ())
        if clear and self._trace is not None:
            self._trace.clear()
        return out

    def _ask(self, op: str, **fields) -> dict:
        if self.lost is not None:
            raise OwnerLost(self.lost)
        r = self.channel.ask(op, **fields)
        acks = r.get("acks")
        if acks:
            self._acked.update(acks)
        if self._acked:
            self._reap()
        return r

    def _reap(self) -> None:
        """Destroy completion events the owner has acknowledged, once they have completed here too."""
        be = self.backend
        for rid in list(self._acked):
            ev = self._done.get(rid)
            if ev is None or be.event_done(ev):
                self._acked.discard(rid)
                if ev is not None:
                    del self._done[rid]
                    be.event_free(ev)

    def _sync(self) -> None:
        self.stats["device_syncs"] += 1
        self.backend.sync(self.device)

    @contextmanager
    def use(self, unit: str, timeout: float | None = None, streams=(), hint: str | None = None):
        """The tensors of one unit, valid inside the block. hint: the unit needed next (a prefetch hint sent with the request).
        streams: other streams that read the weights inside the block (event delivery)."""
        with self.use_many([unit], timeout, streams, hint) as out:
            yield out[unit]

    @contextmanager
    def use_many(self, units, timeout: float | None = None, streams=(), hint: str | None = None):
        """Several units at once, reserved atomically (never nest `use` for units that are needed together)."""
        self._open()
        units = list(units)
        if not self.streaming:                                       # resident: bindings last for the session; same interface
            yield {u: {n: self._resident[n] for n in self.manifest.units[u]} for u in units}
            return
        be = self.backend
        t0 = time.time()
        r = self._ask("acquire", timeout=(timeout if timeout is not None else 120.0) + 30.0, units=units, wait=timeout, hint=hint)
        t1 = time.time()
        self.stats["acquires"] += 1
        self.stats["acquire_seconds"] += t1 - t0
        self.acquire_times.append(t1 - t0)
        if self._trace is not None:
            self._trace.append({"kind": "acquire", "units": units, "start": t0, "end": t1})
        leases = r["leases"]
        for unit in units:
            self._tickets.pop(unit, None)
        if hint is not None:
            self.stats["prefetch_sent"] += 1
            if r.get("ticket") is None:
                self.stats["prefetch_dropped"] += 1
            else:
                self._tickets[hint] = r["ticket"]
        out = {}
        abandoned = False
        cur = be.current_stream(self.device) if self.events else None
        streams = list(streams)
        ready: list = []
        try:
            for lease in leases:
                self._leases[lease["lease"]] = lease
            if self.events:                                          # readiness before use: every consuming stream waits for the transfer
                for lease in leases:
                    ev = be.event_import(lease["ready"], self.device)
                    ready.append(ev)
                    if not be.event_done(ev):
                        self.stats["ready_pending"] += 1             # bound while its transfer was still in flight
                    for st in [cur] + streams:
                        be.event_wait(ev, st, alive=self._owner_alive, timeout=(timeout if timeout is not None else 120.0) + 30.0)
            for lease in leases:
                buf = self._slots[lease["slot"]]
                out[lease["unit"]] = {p.name: view(buf, p.slot_offset, p.spec) for p in self._layout.slot_layout(lease["unit"])}
            yield out
        except GeneratorExit:                                        # the block was never left: the context object was dropped
            abandoned = True
            raise
        finally:
            for d in out.values():
                d.clear()
            out.clear()
            ids = [lease["lease"] for lease in leases]
            for i in ids:
                self._leases.pop(i, None)
            if self.lost is None:
                done = None
                if self.events:
                    # Completion before reuse: an event recorded after everything enqueued on the consuming streams. The owner
                    # overwrites the slot only after it; this process keeps it until the owner acknowledges it.
                    ready.clear()                                    # the imported ready events are dropped before the owner may drop its own
                    for st in streams:
                        j = be.event_new(self.device, interprocess=False)
                        be.event_record(j, st)
                        be.event_wait(j, cur)
                        be.event_free(j)
                    ev = be.event_new(self.device)
                    be.event_record(ev, cur)
                    rid = uuid.uuid4().hex
                    self._done[rid] = ev
                    done = {"id": rid, "handle": be.event_export(ev)}
                    if self._trace is not None:
                        self._trace_pending.append((ev, {"kind": "compute", "units": units, "acquired": t1, "released": time.time()}))
                else:
                    self._sync()                                     # completion: nothing on this device still reads the slots
                try:
                    self._ask("release", leases=ids, done=done)
                except OwnerLost:
                    if not abandoned:                                # inside a `with` block the caller must learn that the owner is gone
                        raise

    def prefetch(self, unit: str) -> bool:
        """Hint that a unit is needed next. Never blocks and never grants access; returns whether the owner took the hint."""
        self._open()
        if not self.streaming:
            return False
        ticket = self._ask("prefetch", unit=unit)["ticket"]
        self.stats["prefetch_sent"] += 1
        if ticket is None:
            self.stats["prefetch_dropped"] += 1
            return False
        self._tickets[unit] = ticket
        return True

    def cancel_prefetch(self, unit: str) -> None:
        ticket = self._tickets.pop(unit, None)
        if ticket is not None:
            self._ask("cancel", ticket=ticket)

    # ---- models
    def wrap(self, adapter, execution: str = "model", prefetch_depth: int = 1):
        """A private model built by the adapter around this session's weights."""
        self._open()
        precision.check(execution=execution, supported=tuple(adapter.executions))
        if prefetch_depth not in (0, 1):
            raise ParamPlaneError("prefetch_depth must be 0 or 1")
        model = adapter.attach(self, execution, prefetch_depth)
        self._attached.append(model)
        return model

    # ---- integrity and reports
    def verify(self, full: bool = False) -> bool:
        """Resident modes: the mapped bytes still carry the checksum the owner took at load (full: every tensor against the manifest)."""
        self._open()
        if self.streaming:
            raise ProtocolError("verify() checks a resident mapping; in streaming mode use verify_unit inside a use() block or `paramplane status --verify`")
        ok = checksum_tensor(self._arena, 0) == self._load_checksum
        if ok and full:
            canon = {n: self._resident[n] for n in self.manifest.tensors}
            ok = not verify_tensors(self.manifest, canon)
        return ok

    def verify_unit(self, tensors: dict[str, torch.Tensor]) -> list[str]:
        """Names of a materialized unit whose bytes differ from the manifest (exact reconstruction check)."""
        return verify_tensors(self.manifest, tensors)

    def report(self) -> dict:
        return {"endpoint": self.endpoint, "cohort": self.cohort["cohort"], "mode": self.mode, "backend": self.cohort["backend"], "checkpoint": self.manifest.identity,
                "delivery": self.delivery, "layout": self.layout, "acquire_latency": percentiles(self.acquire_times),
                "owner": {k: self.owner[k] for k in ("rank", "pid", "device_identity", "incarnation")}, "device": self.device, "session": self.session,
                "numeric": precision.settings(), "manifest_meta": self.manifest.meta, **self.stats}

    # ---- lifetime
    def _open(self) -> None:
        if self._closed:
            raise StaleGeneration("the session is closed: its weight tensors must not be used")

    def close(self) -> None:
        """Wait for this device's work, drop the mappings and end the session. Tensors obtained from this client are invalid afterwards."""
        if self._closed:
            return
        self._closed = True
        self._stop_tracer()
        try:
            import gc
            if self.lost is None and self.streaming and not protocol.pid_alive(self._owner_pid):
                self.lost = f"the owner process {self._owner_pid} is gone; this session is invalid"
            if self.lost is None or not self.events:                 # final drain. With a lost owner a stream may wait forever: no synchronization
                self._sync()
            for ev in self._done.values():                           # every completion event has completed (or the owner is gone)
                self.backend.event_free(ev)
            self._done.clear()
            self._acked.clear()
            self._trace_pending = []
            for model in self._attached:                             # models built on this session lose their bindings with it
                detach = getattr(model, "close", None)
                if callable(detach):
                    detach()
            self._attached = []
            if not self.streaming:
                self._resident.clear()
            self._arena = None
            self._slots = [] if self.streaming else None
            gc.collect()                                             # the owner's memory is unmapped here, not at interpreter exit
            try:
                if self.lost is None:
                    self.channel.ask("bye", timeout=10.0)
            except OwnerLost:
                pass
        finally:
            self.channel.close()
            self.backend.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def private_reference(checkpoint, device: str = "cuda:0", ties=(), manifest: Manifest | None = None) -> tuple[dict[str, torch.Tensor], Manifest]:
    """Explicit private copy for debugging and parity: this process loads the whole checkpoint for itself, in the stored dtypes.
    Not a fallback: nothing selects it automatically. -> ({name: tensor}, manifest)."""
    from .manifest import build_manifest, checkpoint_source
    source = checkpoint_source(checkpoint)
    manifest = manifest or build_manifest(source, ties=ties)
    be = backend_for(device)
    dev = be.torch_device(be.resolve(device))
    canon = {n: source.read(n).to(dev, copy=True) for n in manifest.tensors}
    return {n: canon[manifest.canonical(n).name] for n in manifest.names()}, manifest
