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

  packed  FSDP2's scheme for a parameter group, one-sided. Every tensor is sharded along dimension 0 as in `param`, and, as FSDP2
          does, padded there so that every rank's shard has the same size (c rows, c = ceil(rows / n); a 0-dimensional tensor
          counts as one row; no tensor is kept whole). An owner's shards of a unit are concatenated without gaps into one block,
          the same size and at the same offset on every owner. A unit is then brought with ONE transfer per source owner into a
          staging buffer laid out [owner 0's block][owner 1's block]..., and ONE fused copy-out
          (`torch.split_with_sizes_copy` over the (owners, block) view, the operation FSDP2 uses after its all-gather) writes
          every tensor to its place in the slot. A unit costs owners + 1 operations on the destination device however many
          tensors it has. The price is the staging buffer (one per slot, the size of a padded unit, charged to the plan) and a
          second pass over the bytes. In the slot each tensor occupies its padded size; the tensor is the leading part.

  range   EXPERIMENTAL (exact, but no measured end-to-end benefit so far; see README). Direct per-unit range placement
          (FSDP1's idea, one-sided, per unit): the bytes of a unit, in the order they have in a
          slot, are cut into n contiguous ranges of about equal size, one per owner. Each owner's source buffer holds its range of
          every unit with the slot's own spacing, so a unit is ONE direct copy per source owner straight to its final place: no
          staging buffer, no second pass, and every unit draws from every owner. Cuts fall on multiples of the alignment and may
          split a tensor anywhere (not along a dimension): this is not `Shard(0)` placement and has no DTensor counterpart. A
          tensor tied into a later unit stays where its first unit put it and costs that unit extra ranges; nothing is duplicated.

`unit_copies` is the reconstruction map of a unit: byte ranges of the owners' source buffers and where they land (in the slot for
`flat` and `param`, whose slot layout is `Manifest.unit_layout` and needs no staging; in the staging buffer for `packed`, with
`staging(unit)` describing the copy-out). Ranges that are adjacent at both ends are merged into one transfer.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from .errors import UnsupportedModel
from .manifest import ALIGN, Manifest, Placed, TensorSpec, align

LAYOUT_SCHEMA = 1
KINDS = ("flat", "param", "packed", "range")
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

    # ---- the destination: where a unit's tensors sit in a slot, and how they get there
    def slot_layout(self, unit: str) -> list[Placed]:
        """Where each tensor of a unit sits in a slot (the same for every source layout that needs no staging)."""
        return self.manifest.unit_layout(unit)

    def unit_bytes(self, unit: str) -> int:
        return self.manifest.unit_bytes(unit)

    def max_unit_bytes(self) -> int:
        return max((self.unit_bytes(u) for u in self.manifest.units), default=0)

    def staging(self, unit: str) -> dict | None:
        """None: the transfers of `unit_copies` land in the slot. Otherwise they land in a staging buffer, and this is the copy-out:
        {"rows": owners, "row_bytes": S, "sizes": bytes per owner of each tensor, "outs": [(slot offset, rows * size)]}."""
        return None

    def max_staging_bytes(self) -> int:
        return 0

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
                                  "nbytes": self.manifest.tensors[name].nbytes, "shard_dim": 0 if self.kind in ("param", "packed") else None,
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
        copies = {u: len(self.unit_copies(u)) + (1 if self.staging(u) else 0) for u in self.manifest.units}     # device operations per unit: transfers, and the copy-out
        fan = {u: len({c.rank for c in self.unit_copies(u)}) for u in self.manifest.units}
        return {"kind": self.kind, "schema": LAYOUT_SCHEMA, "identity": self.identity, "owners": self.n, "params": self.params,
                "owner_bytes": self.owner_bytes, "payload_bytes": payload, "padding_bytes": sum(self.owner_bytes) - sum(payload),
                "max_unit_bytes": self.max_unit_bytes(), "staging_bytes": self.max_staging_bytes(),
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


def range_layout(manifest: Manifest, n: int) -> Layout:
    cursor = [0] * n
    pieces: dict[str, list[Piece]] = {name: [] for name in manifest.tensors}
    placed_in: set[str] = set()
    units = list(manifest.units.items()) + [(None, [s.name]) for s in sorted(manifest.tensors.values(), key=lambda s: s.offset)]
    for unit, names in units:
        # this unit's own tensors (not already stored with an earlier unit), at the offsets they have in a slot
        if unit is not None:
            own = [(p.spec, p.slot_offset) for p in {q.spec.name: q for q in manifest.unit_layout(unit)}.values() if p.spec.name not in placed_in and p.spec.nbytes]
        else:
            own = [(manifest.tensors[names[0]], 0)] if names[0] not in placed_in and manifest.tensors[names[0]].nbytes else []
        own.sort(key=lambda so: so[1])
        placed_in.update(spec.name for spec, _ in own)
        placed_in.update(nm for nm in ([manifest.canonical(x).name for x in names] if unit is not None else names))
        total = sum(spec.nbytes for spec, _ in own)
        if not total:
            continue
        cuts = [0] + [min(total, align(total * r // n)) for r in range(1, n)] + [total]      # in the unit's own byte stream
        stream = 0
        base: dict[int, tuple[int, int]] = {}                        # owner -> (start of its range in its buffer, slot offset of its first byte)
        for spec, slot_off in own:
            for rank in range(n):
                a, b = max(stream, cuts[rank]), min(stream + spec.nbytes, cuts[rank + 1])
                if a >= b:
                    continue
                dst = slot_off + (a - stream)
                if rank not in base:
                    base[rank] = (align(cursor[rank]), dst)
                local = base[rank][0] + (dst - base[rank][1])        # the slot's own spacing: the owner's range is one contiguous copy
                pieces[spec.name].append(Piece(rank, a - stream, b - a, local))
                cursor[rank] = local + (b - a)
            stream += spec.nbytes
    return Layout(manifest, "range", n, {"granularity": "unit", "cut": "contiguous byte ranges of the unit's slot image"},
                  {k: tuple(sorted(v, key=lambda p: p.start)) for k, v in pieces.items()}, cursor)


class PackedLayout(Layout):
    """See the module documentation: equal padded shards, one block per owner and unit, a staging buffer and one copy-out."""

    def __init__(self, manifest: Manifest, n: int):
        self.pad: dict[str, int] = {}                                # canonical tensor -> bytes of one owner's padded shard
        self.at: dict[str, int] = {}                                 # canonical tensor -> offset of that shard in every owner's buffer
        pieces: dict[str, tuple[Piece, ...]] = {}
        cursor = 0
        block_of: dict[int, int] = {}
        for name, ui in _order(manifest):
            spec = manifest.tensors[name]
            rows = spec.shape[0] if spec.shape else 1
            if ui not in block_of:                                   # a unit's block starts aligned; inside it the shards are concatenated
                cursor = align(cursor)
                block_of[ui] = cursor
            if spec.nbytes == 0:
                self.pad[name], self.at[name], pieces[name] = 0, cursor, ()
                continue
            row_bytes = spec.nbytes // rows
            c = (rows + n - 1) // n
            self.pad[name], self.at[name] = c * row_bytes, cursor
            ps, first = [], 0
            for rank, k in enumerate(shard_sizes(rows, n)):
                if k:
                    ps.append(Piece(rank, first * row_bytes, k * row_bytes, cursor, (first, first + k)))
                first += k
            pieces[name] = tuple(ps)
            cursor += c * row_bytes
        self._slot: dict[str, list[Placed]] = {}
        self._stage: dict[str, dict | None] = {}
        super().__init__(manifest, "packed", n, {"shard_dim": 0, "padding": "dimension 0 to ceil(rows / owners) rows per owner"}, pieces, [cursor] * n)

    def _unit_tensors(self, unit: str) -> list[str]:
        return list(dict.fromkeys(self.manifest.canonical(name).name for name in self.manifest.units[unit]))

    def slot_layout(self, unit: str) -> list[Placed]:
        if unit not in self._slot:
            if unit not in self.manifest.units:
                raise UnsupportedModel(f"unknown unit {unit!r}")
            where, cursor = {}, 0
            for c in self._unit_tensors(unit):
                where[c] = cursor
                cursor = align(cursor + self.n * self.pad[c])        # the padded tensor: the copy-out writes every owner's padded shard
            self._slot[unit] = [Placed(name, self.manifest.canonical(name), where[self.manifest.canonical(name).name]) for name in self.manifest.units[unit]]
        return self._slot[unit]

    def unit_bytes(self, unit: str) -> int:
        return max((align(p.slot_offset + self.n * self.pad[p.spec.name]) for p in self.slot_layout(unit)), default=0)

    def staging(self, unit: str) -> dict | None:
        if unit not in self._stage:
            where = {p.spec.name: p.slot_offset for p in self.slot_layout(unit)}
            ts = [c for c in self._unit_tensors(unit) if self.pad[c]]
            sizes = [self.pad[c] for c in ts]
            self._stage[unit] = {"rows": self.n, "row_bytes": sum(sizes), "sizes": sizes, "outs": [(where[c], self.n * self.pad[c]) for c in ts]} if ts else None
        return self._stage[unit]

    def max_staging_bytes(self) -> int:
        return max((st["rows"] * st["row_bytes"] for st in (self.staging(u) for u in self.manifest.units) if st), default=0)

    def unit_copies(self, unit: str) -> list[Copy]:
        """One range per source owner into the staging buffer (more only where a tied tensor lives in another unit's block)."""
        if unit not in self._copies:
            st = self.staging(unit)
            out: list[Copy] = []
            if st:
                ts = [c for c in self._unit_tensors(unit) if self.pad[c]]
                payload = {c: {p.rank: p.nbytes for p in self._pieces[c]} for c in ts}
                for rank in range(self.n):
                    col = 0
                    for c in ts:
                        cp = Copy(rank, self.at[c], rank * st["row_bytes"] + col, self.pad[c], payload[c].get(rank, 0))
                        q = out[-1] if out else None
                        if q is not None and q.rank == rank and q.src + q.nbytes == cp.src and q.dst + q.nbytes == cp.dst:
                            out[-1] = Copy(rank, q.src, q.dst, q.nbytes + cp.nbytes, q.payload + cp.payload)
                        else:
                            out.append(cp)
                        col += self.pad[c]
            self._copies[unit] = out
        return self._copies[unit]


def build_layout(manifest: Manifest, kind: str, n: int, **params) -> Layout:
    if kind == "flat":
        if params:
            raise UnsupportedModel(f"the flat layout takes no parameters (got {sorted(params)})")
        return flat_layout(manifest, n)
    if kind == "packed":
        if params:
            raise UnsupportedModel(f"the packed layout takes no parameters (got {sorted(params)})")
        return PackedLayout(manifest, n)
    if kind == "range":
        if params:
            raise UnsupportedModel(f"the range layout takes no parameters (got {sorted(params)})")
        return range_layout(manifest, n)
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
