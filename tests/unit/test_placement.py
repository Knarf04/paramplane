import pytest

from paramplane import Placement, build_manifest
from paramplane.adapters import prefix_units
from paramplane.errors import BackendUnavailable, CapacityExceeded, UnsupportedModel
from paramplane.manifest import ALIGN
from paramplane.placement import auto, pieces, resolve, shard_ranges, slot_plan

from models import MIXED_UNITS, mixed_tensors


def manifest():
    return build_manifest(mixed_tensors(), units=prefix_units(MIXED_UNITS))


def test_shard_ranges_cover_and_pieces_reassemble():
    for total in (0, 64, 4096, 4160, 10 ** 6 + 64):
        for n in (1, 2, 3, 5):
            r = shard_ranges(total, n)
            assert r[0][0] == 0 and r[-1][1] == total and all(r[i][1] == r[i + 1][0] for i in range(n - 1))
            assert all(a % ALIGN == 0 for a, _ in r)
    r = shard_ranges(4096, 3)
    ps = pieces(1000, 2500, r)
    assert ps[0][1] == 1000 and ps[-1][2] == 3500 and all(ps[i][2] == ps[i + 1][1] for i in range(len(ps) - 1))
    assert [p[0] for p in ps] == sorted({p[0] for p in ps})


def test_explicit_modes_are_strict():
    m = manifest()
    p = resolve(m, Placement.shared_resident("cpu"))
    assert p.devices[0].source_bytes == m.total_bytes and p.devices[0].slots == 0
    p = resolve(m, Placement.sharded_stream(["cpu:0", "cpu:1"]))
    assert sum(d.source_bytes for d in p.devices) == m.total_bytes and p.devices[0].slot_bytes >= m.max_unit_bytes() and p.devices[0].slots == 2
    with pytest.raises(UnsupportedModel):
        resolve(m, Placement.replicated(["cpu:0", "cpu:0"]))               # one physical device named twice
    with pytest.raises(CapacityExceeded):
        resolve(m, Placement.shared_resident("cpu"), worker_bytes_per_device=1 << 60)
    with pytest.raises(CapacityExceeded):
        slot_plan(m, Placement.sharded_stream(["cpu:0", "cpu:1"], buffer_bytes_per_device=m.max_unit_bytes() * 2, slots=3))   # budget too small for the slots asked
    with pytest.raises(UnsupportedModel):
        resolve(build_manifest(mixed_tensors()), Placement.sharded_stream(["cpu:0", "cpu:1"]))     # no units declared
    with pytest.raises(BackendUnavailable):
        Placement.sharded_stream(["cpu:0", "cpu:1"], backend="nvshmem")    # not implemented: said so, not imitated
    with pytest.raises(UnsupportedModel):
        Placement("shared_resident", ("cpu:0", "cpu:1"))


def test_auto_planner_reports_its_choice():
    m = manifest()
    assert auto(m, ["cpu"]).placement.mode == "shared_resident"
    p = auto(m, ["cpu:0", "cpu:1"])
    assert p.placement.mode == "replicated" and p.reasons[-1] == "selected replicated" and len(p.devices) == 2
    p = auto(m, ["cpu:0", "cpu:1"], modes=("sharded_stream",))
    assert p.placement.mode == "sharded_stream"
    with pytest.raises(CapacityExceeded) as e:
        auto(m, ["cpu:0", "cpu:1"], worker_bytes_per_device=1 << 60)
    assert "replicated" in str(e.value) and "sharded_stream" in str(e.value)   # every rejected mode with its reason; never fewer devices
    with pytest.raises(CapacityExceeded):
        auto(m, ["cpu:0", "cpu:1"], modes=("shared_resident",))
