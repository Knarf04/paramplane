"""Source layouts (DESIGN.md §17.2): exact reconstruction from the owners' buffers for the edge cases, the reconstruction map,
determinism, and equivalence of the per-parameter layout with DTensor's dimension-0 sharding. No CUDA."""
import json

import numpy as np
import pytest
import torch

from paramplane import build_manifest
from paramplane.adapters import prefix_units
from paramplane.errors import UnsupportedModel
from paramplane.layout import LAYOUT_SCHEMA, build_layout, check, flat_ranges, shard_sizes
from paramplane.manifest import ALIGN, tensor_bytes
from paramplane.placement import Placement

from models import MIXED_UNITS, mixed_tensors


def edge_tensors():
    """Uneven first dimensions, fewer rows than owners, one row, a scalar, an empty tensor, integer / boolean buffers, a matrix whose
    row is not a multiple of the alignment, three dtypes, and a tie across two units."""
    g = torch.Generator().manual_seed(1)
    emb = torch.randn(37, 24, generator=g).to(torch.bfloat16)
    return {"emb.weight": emb, "head.weight": emb, "head.bias": torch.randn(37, generator=g), "head.count": torch.tensor(3, dtype=torch.int64),
            "head.flags": torch.tensor([True, False, True, True, False]), "head.none": torch.zeros(0, 5),
            "blk.0.w": torch.randn(10, 7, generator=g).half(), "blk.0.two": torch.randn(2, 9, generator=g), "blk.0.one": torch.randn(1, 33, generator=g),
            "blk.1.w": torch.randn(64, 3, 5, generator=g).double(), "blk.1.idx": torch.arange(11, dtype=torch.int32), "blk.1.b": torch.randn(13, generator=g).half()}


EDGE_UNITS = ["emb", "blk.*", "head"]


def owner_buffers(man, lay, tensors):
    """What each owner would load: its pieces of every canonical tensor at their local offsets, zero elsewhere."""
    bufs = [np.zeros(n, dtype=np.uint8) for n in lay.owner_bytes]
    for name, spec in man.tensors.items():
        raw = tensor_bytes(tensors[name])
        for p in lay.pieces(name):
            bufs[p.rank][p.local:p.local + p.nbytes] = raw[p.start:p.start + p.nbytes]
    return bufs


def materialize(man, lay, bufs, unit, junk=0xAB):
    slot = np.full(max(man.max_unit_bytes(), ALIGN), junk, dtype=np.uint8)       # a reused slot holds old bytes
    for c in lay.unit_copies(unit):
        slot[c.dst:c.dst + c.nbytes] = bufs[c.rank][c.src:c.src + c.nbytes]
    return slot


@pytest.mark.parametrize("kind,params", [("flat", {}), ("param", {}), ("param", {"min_shard_bytes": 0}), ("param", {"min_shard_bytes": 64})])
@pytest.mark.parametrize("n", [1, 2, 3, 5, 8])
def test_exact_reconstruction_of_every_unit(kind, params, n):
    for tensors, units in ((edge_tensors(), EDGE_UNITS), (mixed_tensors(), MIXED_UNITS)):
        man = build_manifest(tensors, units=prefix_units(units))
        lay = build_layout(man, kind, n, **params)
        check(lay)
        assert lay.n == n and len(lay.owner_bytes) == n
        payload = sum(s.nbytes for s in man.tensors.values())
        assert sum(p.nbytes for name in man.tensors for p in lay.pieces(name)) == payload         # every byte once: nothing replicated, ties stored once
        assert payload <= sum(lay.owner_bytes) <= payload + ALIGN * (len(man.tensors) * n + n)      # only alignment padding on top
        bufs = owner_buffers(man, lay, tensors)
        for unit in man.units:
            slot = materialize(man, lay, bufs, unit)
            for placed in man.unit_layout(unit):
                got = slot[placed.slot_offset:placed.slot_offset + placed.spec.nbytes]
                want = tensor_bytes(tensors[placed.name])
                assert np.array_equal(got, want), (kind, n, unit, placed.name)
                back = torch.from_numpy(got.copy()).view(placed.spec.torch_dtype).reshape(placed.spec.shape) if placed.spec.nbytes else None
                assert back is None or (back.dtype == tensors[placed.name].dtype and torch.equal(back, tensors[placed.name]))   # stored dtype, exact values
            assert sum(c.payload for c in lay.unit_copies(unit)) == sum(p.spec.nbytes for p in {q.spec.name: q for q in man.unit_layout(unit)}.values())


def test_param_layout_follows_dtensor_shard_semantics():
    dt = pytest.importorskip("torch.distributed.tensor")
    tensors = edge_tensors()
    man = build_manifest(tensors, units=prefix_units(EDGE_UNITS))
    for n in (2, 3, 4, 7):
        lay = build_layout(man, "param", n, min_shard_bytes=0)
        bufs = owner_buffers(man, lay, tensors)
        for name, spec in man.tensors.items():
            t = tensors[name] if spec.shape else tensors[name].reshape(1)                          # a scalar is one row
            shards, _ = dt.Shard(0)._split_tensor(t, n, with_padding=False, contiguous=True)        # DTensor's own local shards of this tensor
            pieces = {p.rank: p for p in lay.pieces(name)}
            assert sum(p.nbytes for p in pieces.values()) == spec.nbytes
            for rank, shard in enumerate(shards):
                size, offset = dt.Shard.local_shard_size_and_offset(t.shape[0], n, rank)
                if shard.numel() == 0:
                    assert rank not in pieces                                                       # an empty shard stores nothing
                    continue
                p = pieces[rank]
                assert p.rows == (offset, offset + size) and shard.shape[0] == size
                assert np.array_equal(bufs[rank][p.local:p.local + p.nbytes], tensor_bytes(shard.contiguous()))   # the same bytes DTensor would keep on this rank
    assert shard_sizes(5, 3) == [2, 2, 1] and shard_sizes(2, 3) == [1, 1, 0] and shard_sizes(9, 4) == [3, 3, 3, 0] and shard_sizes(0, 2) == [0, 0]


def test_small_tensors_stay_whole_and_travel_together():
    tensors = edge_tensors()
    man = build_manifest(tensors, units=prefix_units(EDGE_UNITS))
    lay = build_layout(man, "param", 3, min_shard_bytes=1 << 16)                                    # everything here is "small"
    assert all(len(lay.pieces(n)) <= 1 for n in man.tensors)
    order = [n for names in man.units.values() for n in names if n in man.tensors]
    first_unit = {n: next(i for i, names in enumerate(man.units.values()) if n in names or any(man.aliases.get(a) == n for a in names)) for n in order}
    for name in order:
        assert [p.rank for p in lay.pieces(name)] in ([first_unit[name] % 3], [])                    # one home owner per unit (a tied tensor: its first unit's)
    assert len(lay.unit_copies("blk.0")) == 1 and len(lay.unit_copies("blk.1")) == 1                   # one contiguous range, not one transfer per tensor
    assert len(lay.unit_copies("head")) == 2                                                          # its own tensors, and the tied one from its first unit's home
    split = build_layout(man, "param", 3, min_shard_bytes=64)
    assert split.summary()["split_tensors"] > 0 and split.summary()["max_sources_per_unit"] == 3     # a unit draws from every owner
    whole = build_layout(man, "param", 3, min_shard_bytes=0)
    assert whole.summary()["whole_tensors"] <= 4                                                      # only one-row and scalar tensors are left unsplit


def test_layout_is_deterministic_versioned_and_readable():
    man = build_manifest(edge_tensors(), units=prefix_units(EDGE_UNITS))
    a, b = build_layout(man, "param", 4), build_layout(man, "param", 4)
    assert a.identity == b.identity and a.identity != build_layout(man, "param", 3).identity
    assert a.identity != build_layout(man, "param", 4, min_shard_bytes=0).identity and a.identity != build_layout(man, "flat", 4).identity
    other = build_manifest({**edge_tensors(), "blk.0.w": torch.zeros(10, 7).half()}, units=prefix_units(EDGE_UNITS))
    assert build_layout(other, "param", 4).identity != a.identity                                   # tied to the checkpoint
    doc = json.loads(build_layout(man, "param", 4, min_shard_bytes=0).to_json())
    assert doc["layout_schema"] == LAYOUT_SCHEMA and doc["kind"] == "param" and doc["owners"] == 4 and doc["aliases"] == {"head.weight": "emb.weight"}
    w = doc["tensors"]["blk.0.w"]
    assert w["shape"] == [10, 7] and w["dtype"] == "float16" and w["shard_dim"] == 0 and [p["rows"] for p in w["pieces"]] == [[0, 3], [3, 6], [6, 9], [9, 10]]
    assert all(p["local_offset"] % ALIGN == 0 for t in doc["tensors"].values() for p in t["pieces"])
    assert doc["tensors"]["head.none"]["pieces"] == [] and [p["owner"] for p in doc["tensors"]["head.count"]["pieces"]] == [0]
    assert "head.weight" not in doc["tensors"] and set(doc["units"]) == set(man.units)               # the tied tensor is stored once
    flat = build_layout(man, "flat", 3)
    assert flat.ranges == flat_ranges(man.total_bytes, 3) and flat.owner_bytes == [hi - lo for lo, hi in flat.ranges]
    with pytest.raises(UnsupportedModel):
        build_layout(man, "flat", 3, min_shard_bytes=0)
    with pytest.raises(UnsupportedModel):
        build_layout(man, "striped", 3)
    p = Placement.sharded_stream(["cpu:0", "cpu:1"], min_shard_bytes=0)
    assert p.build_layout(man).identity == build_layout(man, "param", 2, min_shard_bytes=0).identity and Placement.shared_resident("cpu").build_layout(man) is None


DTENSOR_RANK = """
import sys, torch, torch.distributed as dist
sys.path[:0] = sys.argv[4].split("|")
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor
from paramplane import build_manifest
from paramplane.adapters import prefix_units
from paramplane.layout import build_layout
from paramplane.manifest import tensor_bytes
from test_layout import EDGE_UNITS, edge_tensors
rank, n = int(sys.argv[1]), int(sys.argv[2])
dist.init_process_group("gloo", init_method="file://" + sys.argv[3], rank=rank, world_size=n)
mesh = init_device_mesh("cpu", (n,))
tensors = edge_tensors()
man = build_manifest(tensors, units=prefix_units(EDGE_UNITS))
lay = build_layout(man, "param", n, min_shard_bytes=0)
bad = []
for name, spec in man.tensors.items():
    if not spec.shape or not spec.nbytes:
        continue
    local = distribute_tensor(tensors[name], mesh, [Shard(0)]).to_local()        # what a DTensor owner mesh keeps on this rank
    mine = [p for p in lay.pieces(name) if p.rank == rank]
    want = tensor_bytes(tensors[name])[mine[0].start:mine[0].start + mine[0].nbytes] if mine else b""
    if bytes(tensor_bytes(local.contiguous())) != bytes(want) or (mine and local.shape[0] != mine[0].rows[1] - mine[0].rows[0]):
        bad.append(name)
dist.destroy_process_group()
sys.exit(1 if bad else 0)
"""


def test_native_layout_equals_a_real_dtensor_mesh(tmp_path):
    """Three processes form a DeviceMesh and distribute each tensor with Shard(0); every rank's local shard is byte-identical to the
    piece the native layout assigns to that owner. (Setup-time interoperability only: no request path uses DTensor.)"""
    pytest.importorskip("torch.distributed.tensor")
    import os, subprocess, sys
    n = 3
    here = os.path.dirname(os.path.abspath(__file__))
    paths = "|".join([here, os.path.dirname(here)] + [p for p in sys.path if p.endswith("src")])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    procs = [subprocess.Popen([sys.executable, "-c", DTENSOR_RANK, str(r), str(n), str(tmp_path / "rendezvous"), paths], env=env, stderr=subprocess.PIPE, text=True) for r in range(n)]
    try:
        codes = [p.wait(timeout=180) for p in procs]
    except subprocess.TimeoutExpired:
        [p.kill() for p in procs]
        pytest.skip("the gloo process group did not form on this host")
    errs = [p.stderr.read()[-800:] for p in procs]
    if any("RuntimeError" in e and ("gloo" in e.lower() or "connect" in e.lower()) for e in errs):
        pytest.skip("the gloo process group did not form on this host")
    assert codes == [0] * n, errs
