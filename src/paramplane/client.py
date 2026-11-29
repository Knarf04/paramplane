"""Client: a worker's session with the owner of its own device (DESIGN.md §6, §8, §12).

    with Client.connect(endpoint, device="cuda:0", expected_checkpoint=digest) as client:
        weights = client.resident()                      # resident modes: {name: tensor}, mapped once, no copy
        with client.use("layer.3") as w: ...             # streaming: tensors valid inside the block only
        model = client.wrap(adapter)                     # an adapter builds a private model around the shared weights

Shared weights, private state: this object hands out weight tensors only. The mapped memory is writable at the CUDA level; nothing
here writes it, `verify()` detects a persistent change, and adapters refuse the operations that would replace or convert weights.
A worker uses the owner of its own physical device; binding weights from another device is refused.
"""
from __future__ import annotations

import os
import time
from contextlib import contextmanager

import torch

from . import precision, protocol
from .backends import backend_for
from .diagnostics import checksum_tensor, verify_tensors, view
from .errors import IdentityMismatch, OwnerLost, ParamPlaneError, ProtocolError, StaleGeneration
from .manifest import Manifest
from .service import _key, read_cohort


class Client:
    def __init__(self):
        raise ParamPlaneError("use Client.connect(endpoint, device=...)")

    @classmethod
    def connect(cls, endpoint: str, device: str = "cuda:0", expected_checkpoint: str | None = None, timeout: float = 120.0, worker: str | None = None) -> "Client":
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
        self._closed = False
        self._attached: list = []
        self._leases: dict[str, dict] = {}
        self._tickets: dict[str, str] = {}
        self.stats = {"acquires": 0, "acquire_seconds": 0.0, "prefetch_sent": 0, "prefetch_dropped": 0, "attached": time.time()}
        if self.streaming:
            self._slots = [self.backend.import_(h, self.device) for h in r["slots"]]
            self._arena = None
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
    @contextmanager
    def use(self, unit: str, timeout: float | None = None):
        """The tensors of one unit, valid inside the block. Leaving the block waits for this device's work, then releases the lease."""
        with self.use_many([unit], timeout) as out:
            yield out[unit]

    @contextmanager
    def use_many(self, units, timeout: float | None = None):
        """Several units at once, reserved atomically (never nest `use` for units that are needed together)."""
        self._open()
        units = list(units)
        if not self.streaming:                                       # resident: bindings last for the session; same interface
            yield {u: {n: self._resident[n] for n in self.manifest.units[u]} for u in units}
            return
        t0 = time.time()
        r = self.channel.ask("acquire", timeout=(timeout if timeout is not None else 120.0) + 30.0, units=units, wait=timeout)
        self.stats["acquires"] += 1
        self.stats["acquire_seconds"] += time.time() - t0
        leases = r["leases"]
        for unit in units:
            self._tickets.pop(unit, None)
        out = {}
        abandoned = False
        try:
            for lease in leases:
                self._leases[lease["lease"]] = lease
                buf = self._slots[lease["slot"]]
                out[lease["unit"]] = {p.name: view(buf, p.slot_offset, p.spec) for p in self.manifest.unit_layout(lease["unit"])}
            yield out
        except GeneratorExit:                                        # the block was never left: the context object was dropped
            abandoned = True
            raise
        finally:
            for d in out.values():
                d.clear()
            out.clear()
            self.backend.sync(self.device)                           # completion: nothing on this device still reads the slots
            ids = [lease["lease"] for lease in leases]
            for i in ids:
                self._leases.pop(i, None)
            try:
                self.channel.ask("release", leases=ids)
            except OwnerLost:
                if not abandoned:                                    # inside a `with` block the caller must learn that the owner is gone
                    raise

    def prefetch(self, unit: str) -> bool:
        """Hint that a unit is needed next. Never blocks and never grants access; returns whether the owner took the hint."""
        self._open()
        if not self.streaming:
            return False
        ticket = self.channel.ask("prefetch", unit=unit)["ticket"]
        self.stats["prefetch_sent"] += 1
        if ticket is None:
            self.stats["prefetch_dropped"] += 1
            return False
        self._tickets[unit] = ticket
        return True

    def cancel_prefetch(self, unit: str) -> None:
        ticket = self._tickets.pop(unit, None)
        if ticket is not None:
            self.channel.ask("cancel", ticket=ticket)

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
        try:
            import gc
            self.backend.sync(self.device)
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
