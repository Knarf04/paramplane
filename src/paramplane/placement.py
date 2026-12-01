"""Placement: which owner device holds which bytes, and whether the plan fits (DESIGN.md §4, §9, §10).

Modes
  shared_resident    one owner, one device, the full checkpoint; local workers map it
  replicated         one owner per device, each with the full checkpoint; a worker uses the owner of its own device
  sharded_stream     one owner per device, each with a share of every parameter (layout "param": FSDP2-style dimension-0 shards) or
                     a byte range of the arena (layout "flat"); an owner materializes whole units for its local workers into a
                     bounded pool of slots, reading the other owners' pieces one-sidedly. delivery "event": transfers are
                     asynchronous and ordered against computation by interprocess events; "sync": the device is synchronized at
                     every lease boundary (the first version's path, kept for comparison)
  private_reference  no service: one worker loads its own copy (explicit debugging / parity reference)

Capacity model per device g (bytes): resident modes  W + workers + overhead;  sharded  S_g + B_g + workers + overhead, where W is the
checkpoint, S_g the shard, B_g the slot pool. Worker bytes are the caller's declared budget; this module does not measure them.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

from .errors import BackendUnavailable, CapacityExceeded, UnsupportedModel
from .layout import KINDS as LAYOUTS, MIN_SHARD_BYTES, build_layout, flat_ranges
from .manifest import ALIGN, Manifest

MODES = ("shared_resident", "replicated", "sharded_stream", "private_reference")
DELIVERIES = ("event", "sync")


@dataclass(frozen=True)
class Placement:
    mode: str
    devices: tuple[str, ...]
    backend: str = "local"                       # sharded_stream: "peer" (copies from mapped peer allocations) or "nvshmem" (one-sided gets)
    buffer_bytes_per_device: int | None = None   # sharded_stream: slot pool budget B_g
    slots: int | None = None                     # sharded_stream: number of slots (default: as many as the budget holds, at least 2)
    allow_shared_device: bool = False            # tests only: several owners on one physical device
    layout: str = "param"                        # sharded_stream: source layout, "param" (per-parameter shards), "packed" (FSDP2-style: one
                                                 # block per owner and unit, a staging buffer, one copy-out), "range" (each unit cut into
                                                 # one direct contiguous range per owner) or "flat" (byte ranges of the whole checkpoint)
    delivery: str = "event"                      # sharded_stream: "event" (asynchronous, event-ordered) or "sync" (device synchronization)
    min_shard_bytes: int = MIN_SHARD_BYTES       # layout "param": smaller tensors are kept whole on one owner

    @classmethod
    def shared_resident(cls, device: str = "cuda:0") -> "Placement":
        return cls("shared_resident", (device,))

    @classmethod
    def replicated(cls, devices) -> "Placement":
        return cls("replicated", tuple(devices))

    @classmethod
    def sharded_stream(cls, devices, backend: str = "peer", buffer_bytes_per_device: int | None = None, slots: int | None = None,
                       allow_shared_device: bool = False, layout: str = "param", delivery: str = "event",
                       min_shard_bytes: int = MIN_SHARD_BYTES) -> "Placement":
        from .backends import TRANSPORTS
        if backend not in TRANSPORTS:
            raise BackendUnavailable(f"sharded transfer backend {backend!r} is not implemented (available: {TRANSPORTS})")
        return cls("sharded_stream", tuple(devices), backend, buffer_bytes_per_device, slots, allow_shared_device, layout, delivery, int(min_shard_bytes))

    @classmethod
    def private_reference(cls, device: str = "cuda:0") -> "Placement":
        return cls("private_reference", (device,))

    def __post_init__(self):
        if self.mode not in MODES:
            raise UnsupportedModel(f"unknown placement mode {self.mode!r}")
        if not self.devices:
            raise UnsupportedModel("a placement needs at least one device")
        if self.mode in ("shared_resident", "private_reference") and len(self.devices) != 1:
            raise UnsupportedModel(f"{self.mode} uses exactly one device")
        if self.layout not in LAYOUTS:
            raise UnsupportedModel(f"unknown source layout {self.layout!r} (available: {LAYOUTS})")
        if self.delivery not in DELIVERIES:
            raise UnsupportedModel(f"unknown delivery {self.delivery!r} (available: {DELIVERIES})")

    def layout_params(self) -> dict:
        return {"min_shard_bytes": self.min_shard_bytes} if self.layout == "param" else {}

    def build_layout(self, manifest: Manifest):
        """The source layout of a sharded cohort (None for the resident modes)."""
        if self.mode != "sharded_stream":
            return None
        return build_layout(manifest, self.layout, len(self.devices), **self.layout_params())


def shard_ranges(total_bytes: int, n: int) -> list[tuple[int, int]]:
    """The byte ranges of the flat layout (see layout.flat_ranges)."""
    return flat_ranges(total_bytes, n)


def pieces(offset: int, nbytes: int, ranges: list[tuple[int, int]]) -> list[tuple[int, int, int]]:
    """An arena byte range split by owner: [(owner rank, start, stop)] in order."""
    out = []
    for rank, (lo, hi) in enumerate(ranges):
        a, b = max(offset, lo), min(offset + nbytes, hi)
        if a < b:
            out.append((rank, a, b))
    return out


def slot_plan(manifest: Manifest, placement: Placement, layout=None) -> tuple[int, int, int]:
    """(number of slots, bytes per slot, staging bytes per slot) of a sharded owner's materialization pool. The largest unit must
    fit one slot; a layout that stages its transfers (packed) needs a staging buffer per slot, charged to the same budget."""
    if not manifest.units:
        raise UnsupportedModel("sharded_stream needs units: the tensors each execution boundary uses")
    layout = layout if layout is not None else placement.build_layout(manifest)
    slot = max(layout.max_unit_bytes() if layout is not None else manifest.max_unit_bytes(), ALIGN)
    stage = layout.max_staging_bytes() if layout is not None else 0
    budget = placement.buffer_bytes_per_device
    n = placement.slots if placement.slots is not None else (max(2, budget // (slot + stage)) if budget is not None else 2)
    if n < 1:
        raise CapacityExceeded("the slot pool needs at least one slot")
    if budget is not None and n * (slot + stage) > budget:
        raise CapacityExceeded(f"{n} slots of {slot} bytes (the largest unit)" + (f" with {stage} bytes of staging each" if stage else "")
                               + f" exceed the buffer budget of {budget} bytes per device")
    return n, slot, stage


@dataclass
class DevicePlan:
    device: str
    identity: str
    rank: int
    source_range: tuple[int, int] | None        # the arena byte range this owner holds (resident modes and the flat layout)
    source_bytes: int
    slots: int
    slot_bytes: int
    staging_bytes: int                           # per slot: the staging buffer of a packed layout (0 otherwise)
    worker_bytes: int
    required_bytes: int
    free_bytes: int | None


@dataclass
class Plan:
    """A resolved placement with its accounting, and why it was chosen. Returned (and logged) before any owner starts."""
    placement: Placement
    devices: list[DevicePlan]
    checkpoint_bytes: int
    reasons: list[str] = field(default_factory=list)

    layout: dict | None = None                   # sharded_stream: summary of the source layout (kind, identity, bytes per owner)

    def report(self) -> dict:
        p = self.placement
        out = {"mode": p.mode, "backend": p.backend, "checkpoint_bytes": self.checkpoint_bytes,
               "devices": [asdict(d) for d in self.devices], "reasons": self.reasons}
        if p.mode == "sharded_stream":
            out.update(layout=self.layout, delivery=p.delivery)
        return out


def resolve(manifest: Manifest, placement: Placement, worker_bytes_per_device: int = 0, overhead_bytes: int = 0,
            check_capacity: bool = True) -> Plan:
    """Validate one explicit placement (strict: it either fits and is supported, or this raises with the reason)."""
    from .backends import backend_for
    devs, idents, frees = [], [], []
    for d in placement.devices:
        be = backend_for(d)
        r = be.resolve(d)
        devs.append(r)
        idents.append(be.identity(r))
        frees.append(be.capacity(r)[1] if check_capacity else None)
    if len(set(idents)) != len(idents) and not placement.allow_shared_device:
        raise UnsupportedModel(f"the placement names one physical device twice ({idents}); owners need distinct devices")
    W = manifest.total_bytes
    n = len(devs)
    layout = None
    if placement.mode == "sharded_stream":
        from .backends import transport_available
        why = transport_available(placement.backend)
        if why is not None:
            raise BackendUnavailable(why)
        layout = placement.build_layout(manifest)
        nslots, slot, stage = slot_plan(manifest, placement, layout)
        ranges = layout.ranges if layout.ranges is not None else [None] * n
        sizes = layout.owner_bytes
        if placement.backend == "nvshmem":
            if placement.allow_shared_device or any(not d.startswith("cuda") for d in devs):
                raise BackendUnavailable("the NVSHMEM transport needs one distinct CUDA device per owner")
            sizes = [max(sizes)] * n                                 # a symmetric allocation has the same size on every owner (the difference is padding)
    else:
        ranges = [(0, W)] * n
        sizes = [W] * n
        nslots, slot, stage = 0, 0, 0
    plans = []
    for rank, (d, ident, free) in enumerate(zip(devs, idents, frees)):
        src = sizes[rank]
        need = src + nslots * (slot + stage) + worker_bytes_per_device + overhead_bytes
        if free is not None and need > free:
            raise CapacityExceeded(f"{placement.mode} on {d} ({ident}) needs {need} bytes (source {src}, slots {nslots} x {slot} + staging {stage}, "
                                   f"workers {worker_bytes_per_device}, overhead {overhead_bytes}) but {free} are free")
        plans.append(DevicePlan(d, ident, rank, ranges[rank], src, nslots, slot, stage, worker_bytes_per_device, need, free))
    return Plan(placement, plans, W, [f"explicit mode {placement.mode}"], layout.summary() if layout is not None else None)


def auto(manifest: Manifest, devices, worker_bytes_per_device: int = 0, overhead_bytes: int = 0,
         modes=("shared_resident", "replicated", "sharded_stream"), buffer_bytes_per_device: int | None = None,
         layout: str = "param", delivery: str = "event") -> Plan:
    """Pick the first mode of the caller's ordered list that fits the caller's devices. One device: shared_resident. Several: replicated
    when a full copy plus the declared worker budget fits on each, else sharded_stream. The device list is never shortened silently:
    every listed device is used, or the plan fails with every reason collected."""
    devices = tuple(devices)
    reasons = []
    for mode in modes:
        try:
            if mode == "shared_resident":
                if len(devices) != 1:
                    reasons.append("shared_resident: needs exactly one device")
                    continue
                p = Placement.shared_resident(devices[0])
            elif mode == "replicated":
                if len(devices) < 2:
                    reasons.append("replicated: needs at least two devices")
                    continue
                p = Placement.replicated(devices)
            elif mode == "sharded_stream":
                if len(devices) < 2:
                    reasons.append("sharded_stream: needs at least two devices (sharding on one device saves nothing)")
                    continue
                p = Placement.sharded_stream(devices, buffer_bytes_per_device=buffer_bytes_per_device, layout=layout, delivery=delivery)
            else:
                reasons.append(f"{mode}: not selectable automatically")
                continue
            plan = resolve(manifest, p, worker_bytes_per_device, overhead_bytes)
            plan.reasons = reasons + [f"selected {mode}"]
            return plan
        except (CapacityExceeded, UnsupportedModel) as e:
            reasons.append(f"{mode}: {e}")
    raise CapacityExceeded("no allowed mode fits: " + "; ".join(reasons))
