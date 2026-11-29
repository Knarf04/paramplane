"""Checkpoint manifest: tensor identities, byte layout, aliases, units and content digests (DESIGN.md §5).

The canonical checkpoint is one byte arena. Every canonical tensor occupies an aligned byte range of it, in its stored dtype; tied names
are aliases of one canonical tensor and are stored once. Owners hold the arena (resident modes) or a byte range of it (shards). A unit is
the set of tensor names an execution boundary needs; materialized into a slot it has its own aligned layout (`unit_layout`).

Nothing here needs CUDA. Digests are computed from the tensors' bytes: sha256 for identity, and a two-integer checksum that can also be
computed on a GPU, so that any holder of the bytes can check them (`checksum_bytes`, `diagnostics.checksum_tensor`).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

import numpy as np
import torch

from .errors import IdentityMismatch, UnsupportedModel

SCHEMA = 1
ALIGN = 64                      # byte alignment of every tensor in the arena and in a slot
CHECK_MOD = 65521

DTYPES = {str(d).removeprefix("torch."): d for d in (
    torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64, torch.bool)}


def dtype_name(dtype: torch.dtype) -> str:
    name = str(dtype).removeprefix("torch.")
    if name not in DTYPES:
        raise UnsupportedModel(f"tensor dtype {dtype} is not supported as checkpoint storage")
    return name


def align(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def tensor_bytes(t: torch.Tensor) -> np.ndarray:
    """The tensor's values as a flat uint8 array (CPU; no value conversion). Strided or overlapping views are rejected."""
    if t.is_sparse or t.layout != torch.strided:
        raise UnsupportedModel("only dense tensors are supported")
    if not t.is_contiguous():
        raise UnsupportedModel("a non-contiguous (strided) tensor view cannot be stored; pass a contiguous tensor")
    t = t.detach().cpu()
    if t.numel() == 0:
        return np.zeros(0, dtype=np.uint8)
    return t.reshape(-1).view(torch.uint8).numpy()


def checksum_bytes(b: np.ndarray) -> tuple[int, int]:
    """(sum of bytes, position-weighted sum of bytes), both modulo 2**64. The same definition as diagnostics.checksum_tensor."""
    if b.size == 0:
        return 0, 0
    s1 = 0
    s2 = 0
    step = 1 << 24
    for a in range(0, b.size, step):
        c = b[a:a + step].astype(np.uint64)
        w = (np.arange(a, a + c.size, dtype=np.uint64) % CHECK_MOD) + 1
        s1 = (s1 + int(c.sum(dtype=np.uint64))) % (1 << 64)
        s2 = (s2 + int((c * w).sum(dtype=np.uint64))) % (1 << 64)
    return s1, s2


@dataclass(frozen=True)
class TensorSpec:
    """One canonical tensor: where its bytes are in the arena and what they are."""
    name: str
    dtype: str
    shape: tuple[int, ...]
    offset: int
    nbytes: int
    sha256: str
    checksum: tuple[int, int]
    kind: str = "parameter"          # "parameter" or "buffer" (immutable buffer stored in the checkpoint)

    @property
    def torch_dtype(self) -> torch.dtype:
        return DTYPES[self.dtype]


@dataclass(frozen=True)
class Placed:
    """A tensor of a unit inside a slot: model attribute name, canonical spec, byte offset in the slot."""
    name: str
    spec: TensorSpec
    slot_offset: int


class Manifest:
    """Immutable description of a checkpoint. `identity` changes when any tensor's content, dtype, shape, name, alias, unit or the
    recorded metadata (configuration digest, model implementation, adapter, transformations) changes."""

    def __init__(self, tensors: Mapping[str, TensorSpec], aliases: Mapping[str, str] | None = None,
                 units: Mapping[str, Iterable[str]] | None = None, meta: Mapping | None = None):
        self.tensors = dict(tensors)
        self.aliases = dict(aliases or {})
        self.units = {u: tuple(names) for u, names in (units or {}).items()}
        self.meta = dict(meta or {})
        for alias, target in self.aliases.items():
            if target not in self.tensors or alias in self.tensors:
                raise UnsupportedModel(f"alias {alias!r} -> {target!r} does not point at a canonical tensor")
        seen: dict[str, str] = {}
        for unit, names in self.units.items():
            for n in names:
                self.canonical(n)
                if n in seen:
                    raise UnsupportedModel(f"tensor {n!r} is in units {seen[n]!r} and {unit!r}: units must not overlap")
                seen[n] = unit
        self.total_bytes = max((s.offset + s.nbytes for s in self.tensors.values()), default=0)
        self.identity = hashlib.sha256(json.dumps(self._body(), sort_keys=True).encode()).hexdigest()

    # ---- names
    def names(self) -> list[str]:
        """Every model attribute name the checkpoint provides (canonical names and aliases)."""
        return list(self.tensors) + list(self.aliases)

    def canonical(self, name: str) -> TensorSpec:
        key = self.aliases.get(name, name)
        if key not in self.tensors:
            raise UnsupportedModel(f"the checkpoint has no tensor named {name!r}")
        return self.tensors[key]

    # ---- units
    def unit_layout(self, unit: str) -> list[Placed]:
        """Where each tensor of a unit sits in a slot. Tied names inside one unit share one copy."""
        if unit not in self.units:
            raise UnsupportedModel(f"unknown unit {unit!r}")
        out: list[Placed] = []
        where: dict[str, int] = {}
        cursor = 0
        for name in self.units[unit]:
            spec = self.canonical(name)
            if spec.name not in where:
                where[spec.name] = cursor
                cursor = align(cursor + spec.nbytes)
            out.append(Placed(name, spec, where[spec.name]))
        return out

    def unit_bytes(self, unit: str) -> int:
        lay = self.unit_layout(unit)
        return max((align(p.slot_offset + p.spec.nbytes) for p in lay), default=0)

    def max_unit_bytes(self) -> int:
        return max((self.unit_bytes(u) for u in self.units), default=0)

    def with_units(self, units: Mapping[str, Iterable[str]] | Callable[[list[str]], Mapping[str, Iterable[str]]], **meta) -> "Manifest":
        if callable(units):
            units = units(self.names())
        return Manifest(self.tensors, self.aliases, units, {**self.meta, **meta})

    # ---- serialization
    def _body(self) -> dict:
        return {"schema": SCHEMA,
                "tensors": {n: [s.dtype, list(s.shape), s.offset, s.nbytes, s.sha256, list(s.checksum), s.kind] for n, s in sorted(self.tensors.items())},
                "aliases": dict(sorted(self.aliases.items())), "units": [[u, list(v)] for u, v in self.units.items()], "meta": self.meta}   # units keep their declared (execution) order

    def to_json(self) -> str:
        return json.dumps(self._body(), sort_keys=True)

    @classmethod
    def from_json(cls, text: str, expect_identity: str | None = None) -> "Manifest":
        body = json.loads(text)
        if body.get("schema") != SCHEMA:
            raise IdentityMismatch(f"manifest schema {body.get('schema')} is not {SCHEMA}")
        tensors = {n: TensorSpec(n, v[0], tuple(v[1]), v[2], v[3], v[4], (v[5][0], v[5][1]), v[6]) for n, v in body["tensors"].items()}
        m = cls(tensors, body["aliases"], dict((u, names) for u, names in body["units"]), body["meta"])
        if expect_identity is not None and m.identity != expect_identity:
            raise IdentityMismatch(f"manifest identity {m.identity[:16]} is not the expected {expect_identity[:16]}")
        return m

    def summary(self) -> dict:
        by: dict[str, int] = {}
        for s in self.tensors.values():
            by[s.dtype] = by.get(s.dtype, 0) + s.nbytes
        return {"identity": self.identity, "tensors": len(self.tensors), "aliases": len(self.aliases), "units": len(self.units),
                "total_bytes": self.total_bytes, "bytes_by_dtype": by, "max_unit_bytes": self.max_unit_bytes(), "meta": self.meta}


# ---------------------------------------------------------------------------------------------- sources
class DictSource:
    """Checkpoint tensors held in memory (tests, small models). Tensors that share storage are ties."""

    def __init__(self, tensors: Mapping[str, torch.Tensor], buffers: Iterable[str] = ()):
        self.tensors = {k: v.detach().cpu() for k, v in tensors.items()}
        self.buffers = set(buffers)

    def names(self) -> list[str]:
        return list(self.tensors)

    def read(self, name: str) -> torch.Tensor:
        return self.tensors[name]

    def storage_key(self, name: str):
        t = self.tensors[name]
        return (t.untyped_storage().data_ptr(), t.storage_offset(), tuple(t.shape), str(t.dtype)) if t.numel() else None


class SafetensorsSource:
    """Checkpoint files in safetensors format. Each tensor is read on demand in the dtype the file records for it."""

    def __init__(self, paths: Iterable[str], buffers: Iterable[str] = ()):
        self.paths = [str(p) for p in paths]
        self.buffers = set(buffers)
        self._where: dict[str, str] | None = None

    def _index(self) -> dict[str, str]:
        if self._where is None:
            try:
                from safetensors import safe_open
            except ImportError as e:                                 # optional dependency
                from .errors import BackendUnavailable
                raise BackendUnavailable("reading safetensors checkpoints needs the 'safetensors' package") from e
            where = {}
            for p in self.paths:
                with safe_open(p, framework="pt") as f:
                    for k in f.keys():
                        if k in where:
                            raise UnsupportedModel(f"tensor {k!r} appears in two checkpoint files")
                        where[k] = p
            self._where = where
        return self._where

    def names(self) -> list[str]:
        return sorted(self._index())

    def read(self, name: str) -> torch.Tensor:
        from safetensors import safe_open
        with safe_open(self._index()[name], framework="pt") as f:
            return f.get_tensor(name)

    def storage_key(self, name: str):
        return None                                                  # files store every name separately; ties come from the caller

    def __getstate__(self):
        return {"paths": self.paths, "buffers": self.buffers, "_where": None}


def checkpoint_source(checkpoint) -> DictSource | SafetensorsSource:
    """A directory or file(s) of safetensors, or a mapping of tensors."""
    import os
    if isinstance(checkpoint, (DictSource, SafetensorsSource)):
        return checkpoint
    if isinstance(checkpoint, Mapping):
        return DictSource(checkpoint)
    paths = [checkpoint] if isinstance(checkpoint, (str, os.PathLike)) else list(checkpoint)
    files: list[str] = []
    for p in paths:
        p = str(p)
        if os.path.isdir(p):
            files += sorted(os.path.join(p, f) for f in os.listdir(p) if f.endswith(".safetensors"))
        else:
            files.append(p)
    if not files:
        raise UnsupportedModel(f"no .safetensors file found in {checkpoint!r}")
    return SafetensorsSource(files)


def build_manifest(source, ties: Iterable[Iterable[str]] = (), units=None, meta: Mapping | None = None) -> Manifest:
    """Read every tensor once, in its stored dtype, and lay the canonical tensors out in the arena.

    ties: groups of names that are one tensor in the model (for example an embedding tied to the output head). A tie is recorded only
    when declared here or when the source holds the names in the same storage; equal values alone never make a tie. Declared ties must
    hold equal bytes where the checkpoint stores both names; a name the checkpoint omits becomes an alias of the stored one."""
    source = checkpoint_source(source)
    names = source.names()
    present = set(names)
    alias_of: dict[str, str] = {}
    for group in ties:
        group = list(group)
        have = [n for n in group if n in present]
        if not have:
            raise UnsupportedModel(f"none of the tied names {group} is in the checkpoint")
        for n in group:
            if n != have[0]:
                alias_of[n] = have[0]
    by_storage: dict = {}
    for n in names:
        key = source.storage_key(n)
        if key is not None and n not in alias_of:
            if key in by_storage:
                alias_of[n] = by_storage[key]
            else:
                by_storage[key] = n
    from .diagnostics import checksum_tensor
    tensors: dict[str, TensorSpec] = {}
    digests: dict[str, str] = {}
    cursor = 0
    for n in names:
        t = source.read(n)                                           # read once, in its stored dtype
        b = tensor_bytes(t)
        digests[n] = hashlib.sha256(memoryview(b)).hexdigest()
        if n in alias_of:
            continue
        check = checksum_tensor(torch.from_numpy(b)) if b.size else (0, 0)       # the same definition as checksum_bytes, multi-threaded
        tensors[n] = TensorSpec(n, dtype_name(t.dtype), tuple(t.shape), cursor, int(b.size), digests[n], check, "buffer" if n in source.buffers else "parameter")
        cursor = align(cursor + int(b.size))
    for alias, target in alias_of.items():
        if alias in present:
            ta, tt = source.read(alias), source.read(target)
            if digests[alias] != digests[target] or ta.dtype != tt.dtype or ta.shape != tt.shape:
                raise UnsupportedModel(f"{alias!r} is declared tied to {target!r} but the checkpoint stores different tensors for them")
    m = Manifest(tensors, alias_of, None, meta)
    return m.with_units(units) if units is not None else m
