"""Source layout of a sharded cohort: which owner holds which bytes of each canonical tensor (DESIGN.md §9, §17.2).

A layout is a pure function of (manifest, kind, number of owners, parameters): every process rebuilds it and compares `identity`.
The manifest stays the description of the checkpoint; the layout only says where its bytes are kept. Two kinds:

  flat    the checkpoint arena cut into n contiguous byte ranges (the first version's placement; kept as the comparison path).
          Owner r's source buffer is arena[lo_r:hi_r].
  param   per-parameter sharding along dimension 0, the default layout of FSDP2 / DTensor `Shard(0)` on a one-dimensional mesh:
          rank r holds rows [r*c, min((r+1)*c, rows)) with c = ceil(rows / n), so late ranks may hold fewer rows or none.
          Each owner's source buffer packs its pieces, each at an aligned offset, in unit (execution) order.

Deterministic treatment of the edge cases in `param`:
  * a 0-dimensional tensor is treated as one row;
  * a tensor smaller than `min_shard_bytes` is not split: it is kept whole on one "home" owner, the same owner for every small tensor
    of a unit (unit index modulo n), so that a unit's small tensors travel as one contiguous range. `min_shard_bytes=0` shards every
    tensor exactly as DTensor does (including empty shards);
  * an empty tensor has no piece anywhere;
  * nothing is replicated: every byte of every canonical tensor is on exactly one owner; a tied tensor is stored once.

`unit_copies` is the reconstruction map of a unit: byte ranges of the owners' source buffers and where they land in a slot (the slot
layout is `Manifest.unit_layout`, the same for every source layout, so no unpacking and no staging is needed at the destination).
Ranges that are adjacent at both ends are merged into one transfer.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from .errors import UnsupportedModel
from .manifest import ALIGN, Manifest, TensorSpec, align

LAYOUT_SCHEMA = 1
KINDS = ("flat", "param")
MIN_SHARD_BYTES = 1 << 16


@dataclass(frozen=True)
class Piece:
    """A contiguous part of one canonical tensor on one owner."""
    rank: int
    start: int                 # byte offset inside the tensor
    nbytes: int
    local: int                 # byte offset inside the owner's source buffer
    rows: tuple[int, int] | None = None      # param layout: the dimension-0 extent [first, stop) of this piece


@dataclass(frozen=True)
class Copy:
    """One transfer of a unit's reconstruction: source owner, offset in its buffer, offset in the slot, length (padding inside a
    merged range included) and the tensor bytes it carries."""
    rank: int
    src: int
    dst: int
    nbytes: int
    payload: int


def shard_sizes(rows: int, n: int) -> list[int]:
    """Rows per rank of a dimension of `rows` entries sharded over n ranks (torch.chunk / DTensor Shard semantics)."""
    full = (rows + n - 1) // n
    return [max(min(rows, full * (r + 1)) - full * r, 0) for r in range(n)]


def flat_ranges(total_bytes: int, n: int) -> list[tuple[int, int]]:
    """n contiguous byte ranges of the arena, balanced, cut at aligned offsets. They cover [0, total_bytes) exactly."""
    cuts = [0] + [min(total_bytes, align(total_bytes * i // n)) for i in range(1, n)] + [total_bytes]
    return [(cuts[i], cuts[i + 1]) for i in range(n)]


class Layout:
    def __init__(self, manifest: Manifest, kind: str, n: int, params: dict, pieces: dict[str, tuple[Piece, ...]], owner_bytes: list[int],
                 ranges: list[tuple[int, int]] | None = None):
        self.manifest, self.kind, self.n, self.params = manifest, kind, n, dict(params)
        self._pieces, self.owner_bytes, self.ranges = pieces, list(owner_bytes), ranges
        self._copies: dict[str, list[Copy]] = {}
        self.identity = hashlib.sha256(json.dumps(self._body(), sort_keys=True).encode()).hexdigest()

    # ---- lookup
    def pieces(self, name: str) -> tuple[Piece, ...]:
        """The pieces of a tensor (canonical name or alias), ordered by `start`. They cover its bytes exactly once; none is empty."""
        return self._pieces[self.manifest.canonical(name).name]

    def owner_pieces(self, rank: int) -> list[tuple[TensorSpec, Piece]]:
        """Everything one owner stores, in the order of its source buffer."""
        out = [(self.manifest.tensors[name], p) for name, ps in self._pieces.items() for p in ps if p.rank == rank]
        return sorted(out, key=lambda sp: sp[1].local)

    def unit_copies(self, unit: str) -> list[Copy]:
        """The transfers that reconstruct a unit in a slot, grouped by source owner. Whole tensors (and a tensor's last piece followed
        by the next tensor's first piece) that are adjacent in the source buffer and in the slot are merged into one range; the
        alignment padding between them (less than ALIGN bytes) rides along: it is zero at the source and unused in the slot."""
        if unit not in self._copies:
            raw: list[tuple[Copy, bool, bool]] = []                  # (copy, starts at its tensor's first byte, ends at its last byte)
            seen = set()
            for placed in self.manifest.unit_layout(unit):
                if placed.spec.name in seen:
                    continue
                seen.add(placed.spec.name)
                for p in self._pieces[placed.spec.name]:
                    raw.append((Copy(p.rank, p.local, placed.slot_offset + p.start, p.nbytes, p.nbytes), p.start == 0, p.start + p.nbytes == placed.spec.nbytes))
            raw.sort(key=lambda c: (c[0].rank, c[0].src))
            out: list[Copy] = []
            tail = False
            for c, head, ends in raw:
                if out:
                    q = out[-1]
                    gap = c.src - (q.src + q.nbytes)
                    # Mergeable only across a tensor boundary (the previous range ends its tensor, this one starts its tensor): the
                    # bytes in between are then alignment padding at both ends, and no other owner's part of a tensor lies there.
                    if q.rank == c.rank and tail and head and 0 <= gap < ALIGN and c.dst - (q.dst + q.nbytes) == gap:
                        out[-1] = Copy(q.rank, q.src, q.dst, c.src + c.nbytes - q.src, q.payload + c.payload)
                        tail = ends
                        continue
                out.append(c)
                tail = ends
            self._copies[unit] = out
        return self._copies[unit]

    # ---- description
    def _body(self) -> dict:
        return {"layout_schema": LAYOUT_SCHEMA, "kind": self.kind, "owners": self.n, "params": self.params, "checkpoint": self.manifest.identity,
                "align": ALIGN, "owner_bytes": self.owner_bytes, "ranges": self.ranges,
                "tensors": {name: [[p.rank, p.start, p.nbytes, p.local, list(p.rows) if p.rows is not None else None] for p in ps]
                            for name, ps in sorted(self._pieces.items())}}

    def to_json(self) -> str:
        """The full, independently readable record: for each canonical tensor its global shape and dtype, the shard dimension, and
        for each piece the owner, the extent along that dimension, the byte range in the tensor and the offset in the owner's buffer."""
        body = self._body()
        body["identity"] = self.identity
        body["tensors"] = {name: {"shape": list(self.manifest.tensors[name].shape), "dtype": self.manifest.tensors[name].dtype,
                                  "nbytes": self.manifest.tensors[name].nbytes, "shard_dim": 0 if self.kind == "param" else None,
                                  "pieces": [{"owner": p.rank, "rows": list(p.rows) if p.rows is not None else None, "start": p.start, "nbytes": p.nbytes,
                                              "local_offset": p.local} for p in ps]}
                           for name, ps in sorted(self._pieces.items())}
        body["aliases"] = dict(sorted(self.manifest.aliases.items()))
        body["units"] = {u: [[c.rank, c.src, c.dst, c.nbytes, c.payload] for c in self.unit_copies(u)] for u in self.manifest.units}
        return json.dumps(body, sort_keys=True)

    def summary(self) -> dict:
        split = sum(1 for ps in self._pieces.values() if len(ps) > 1)
        payload = [0] * self.n
        for ps in self._pieces.values():
            for p in ps:
                payload[p.rank] += p.nbytes
        copies = {u: len(self.unit_copies(u)) for u in self.manifest.units}
        fan = {u: len({c.rank for c in self.unit_copies(u)}) for u in self.manifest.units}
        return {"kind": self.kind, "schema": LAYOUT_SCHEMA, "identity": self.identity, "owners": self.n, "params": self.params,
                "owner_bytes": self.owner_bytes, "payload_bytes": payload, "padding_bytes": sum(self.owner_bytes) - sum(payload),
                "split_tensors": split, "whole_tensors": sum(1 for ps in self._pieces.values() if len(ps) == 1),
                "max_copies_per_unit": max(copies.values(), default=0), "mean_copies_per_unit": (sum(copies.values()) / len(copies)) if copies else 0.0,
                "min_sources_per_unit": min(fan.values(), default=0), "max_sources_per_unit": max(fan.values(), default=0)}


def _order(manifest: Manifest) -> list[tuple[str, int]]:
    """Canonical tensors in unit (execution) order, each with the index of the first unit that uses it; tensors of no unit follow in
    arena order."""
    out: list[tuple[str, int]] = []
    seen: set[str] = set()
    for ui, (unit, names) in enumerate(manifest.units.items()):
        for n in names:
            c = manifest.canonical(n).name
            if c not in seen:
                seen.add(c)
                out.append((c, ui))
    rest = sorted((s for s in manifest.tensors.values() if s.name not in seen), key=lambda s: s.offset)
    return out + [(s.name, len(manifest.units) + i) for i, s in enumerate(rest)]


def flat_layout(manifest: Manifest, n: int) -> Layout:
    ranges = flat_ranges(manifest.total_bytes, n)
    pieces: dict[str, tuple[Piece, ...]] = {}
    for spec in manifest.tensors.values():
        ps = []
        for rank, (lo, hi) in enumerate(ranges):
            a, b = max(spec.offset, lo), min(spec.offset + spec.nbytes, hi)
            if a < b:
                ps.append(Piece(rank, a - spec.offset, b - a, a - lo))
        pieces[spec.name] = tuple(ps)
    return Layout(manifest, "flat", n, {}, pieces, [hi - lo for lo, hi in ranges], ranges)


def param_layout(manifest: Manifest, n: int, min_shard_bytes: int = MIN_SHARD_BYTES) -> Layout:
    cursor = [0] * n
    pieces: dict[str, tuple[Piece, ...]] = {}

    def put(rank: int, nbytes: int) -> int:
        at = align(cursor[rank])
        cursor[rank] = at + nbytes
        return at

    for name, ui in _order(manifest):
        spec = manifest.tensors[name]
        rows = spec.shape[0] if spec.shape else 1
        if spec.nbytes == 0:
            pieces[name] = ()
        elif spec.nbytes < min_shard_bytes:
            home = ui % n
            pieces[name] = (Piece(home, 0, spec.nbytes, put(home, spec.nbytes), (0, rows)),)
        else:
            row_bytes = spec.nbytes // rows
            ps, first = [], 0
            for rank, k in enumerate(shard_sizes(rows, n)):
                if k:
                    ps.append(Piece(rank, first * row_bytes, k * row_bytes, put(rank, k * row_bytes), (first, first + k)))
                first += k
            pieces[name] = tuple(ps)
    return Layout(manifest, "param", n, {"min_shard_bytes": int(min_shard_bytes), "shard_dim": 0}, pieces, cursor)


def build_layout(manifest: Manifest, kind: str, n: int, **params) -> Layout:
    if kind == "flat":
        if params:
            raise UnsupportedModel(f"the flat layout takes no parameters (got {sorted(params)})")
        return flat_layout(manifest, n)
    if kind == "param":
        return param_layout(manifest, n, **params)
    raise UnsupportedModel(f"unknown source layout {kind!r} (available: {KINDS})")


def check(layout: Layout) -> None:
    """Structural self-check: every tensor covered exactly once, no two pieces of an owner overlap, everything inside the buffers."""
    spans: list[list[tuple[int, int]]] = [[] for _ in range(layout.n)]
    for name, spec in layout.manifest.tensors.items():
        at = 0
        for p in layout.pieces(name):
            if p.start != at or p.nbytes <= 0:
                raise UnsupportedModel(f"layout: {name} is not covered contiguously at byte {at}")
            at += p.nbytes
            spans[p.rank].append((p.local, p.local + p.nbytes))
        if at != spec.nbytes:
            raise UnsupportedModel(f"layout: {name} has {at} of {spec.nbytes} bytes placed")
    for rank, sp in enumerate(spans):
        sp.sort()
        if any(a[1] > b[0] for a, b in zip(sp, sp[1:])) or (sp and sp[-1][1] > layout.owner_bytes[rank]):
            raise UnsupportedModel(f"layout: pieces of owner {rank} overlap or leave its buffer")
