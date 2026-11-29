import numpy as np
import pytest
import torch

from paramplane import build_manifest
from paramplane.adapters import prefix_units
from paramplane.diagnostics import checksum_tensor
from paramplane.errors import IdentityMismatch, UnsupportedModel
from paramplane.manifest import ALIGN, DictSource, Manifest, checksum_bytes, tensor_bytes

from models import MIXED_UNITS, mixed_tensors


def test_layout_dtypes_and_aliases():
    t = mixed_tensors()
    m = build_manifest(DictSource(t, buffers=["head.steps", "head.mask"]), units=prefix_units(MIXED_UNITS))
    assert m.aliases == {"head.weight": "emb.weight"}                      # one storage: a tie; stored once
    assert set(m.names()) == set(t)
    assert m.tensors["emb.weight"].dtype == "bfloat16" and m.tensors["layers.0.w"].dtype == "float16"
    assert m.tensors["head.steps"].shape == () and m.tensors["head.steps"].dtype == "int64" and m.tensors["head.steps"].kind == "buffer"
    assert m.tensors["head.mask"].dtype == "bool" and m.tensors["head.empty"].nbytes == 0
    spans = sorted((s.offset, s.offset + s.nbytes) for s in m.tensors.values())
    assert all(a % ALIGN == 0 for a, _ in spans) and all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1))
    assert m.total_bytes == max(b for _, b in spans)
    assert list(m.units) == ["emb", "layers.0", "layers.1", "layers.2", "layers.3", "head"]      # declared execution order survives
    lay = m.unit_layout("head")
    assert {p.name for p in lay} == set(m.units["head"]) and m.unit_bytes("head") <= m.max_unit_bytes()


def test_equal_values_are_not_a_tie_and_declared_ties_are_checked():
    a = torch.randn(4, 4)
    m = build_manifest({"x.w": a, "y.w": a.clone()})
    assert not m.aliases and len(m.tensors) == 2                           # equal values, separate storage: two tensors
    m = build_manifest({"x.w": a, "y.w": a.clone()}, ties=[("x.w", "y.w")])
    assert m.aliases == {"y.w": "x.w"}                                     # declared and equal: one tensor
    m = build_manifest({"x.w": a}, ties=[("x.w", "y.w")])
    assert m.aliases == {"y.w": "x.w"}                                     # the checkpoint omits the tied name
    with pytest.raises(UnsupportedModel):
        build_manifest({"x.w": a, "y.w": a + 1}, ties=[("x.w", "y.w")])   # declared tied, stored different


def test_identity_and_roundtrip():
    t = mixed_tensors()
    m = build_manifest(t, units=prefix_units(MIXED_UNITS), meta={"adapter": "a/1"})
    again = Manifest.from_json(m.to_json(), expect_identity=m.identity)
    assert again.identity == m.identity and list(again.units) == list(m.units)
    t2 = dict(t)
    t2["layers.2.b"] = t["layers.2.b"].clone()
    t2["layers.2.b"][3] += 1e-3
    assert build_manifest(t2, units=prefix_units(MIXED_UNITS), meta={"adapter": "a/1"}).identity != m.identity      # one value
    assert build_manifest(t, units=prefix_units(MIXED_UNITS), meta={"adapter": "a/2"}).identity != m.identity       # recorded metadata
    assert build_manifest({k: (v.float() if k == "layers.0.w" else v) for k, v in t.items()}, units=prefix_units(MIXED_UNITS), meta={"adapter": "a/1"}).identity != m.identity   # a dtype
    with pytest.raises(IdentityMismatch):
        Manifest.from_json(m.to_json(), expect_identity="0" * 64)


def test_rejections():
    with pytest.raises(UnsupportedModel):
        build_manifest({"a.w": torch.randn(4, 4).t()})                     # strided view
    with pytest.raises(UnsupportedModel):
        build_manifest({"a.w": torch.randn(2, 2).to(torch.complex64)})     # unsupported storage dtype
    m = build_manifest(mixed_tensors())
    with pytest.raises(UnsupportedModel):
        m.with_units({"u1": ["emb.weight"], "u2": ["emb.weight"]})         # overlapping units
    with pytest.raises(UnsupportedModel):
        m.with_units(prefix_units(["emb", "layers.*"]))                    # tensors left in no unit
    with pytest.raises(UnsupportedModel):
        m.with_units({"u": ["nope"]})


def test_checksum_definitions_agree():
    g = torch.Generator().manual_seed(1)
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.int64, torch.bool):
        t = (torch.randn(1000, 37, generator=g) * 100).to(dtype)
        b = tensor_bytes(t)
        assert checksum_bytes(b) == checksum_tensor(torch.from_numpy(b.copy()))
    b = np.arange(200000, dtype=np.uint8)
    full = torch.from_numpy(b.copy())
    assert checksum_tensor(full[5000:], start=0) != checksum_tensor(full[5000:], start=5000)      # the range checksum is position-aware
    flipped = full.clone(); flipped[123456] ^= 1
    assert checksum_tensor(flipped) != checksum_tensor(full)
    swapped = full.clone(); swapped[10], swapped[11] = full[11], full[10]
    assert checksum_tensor(swapped) != checksum_tensor(full)                                      # a permutation changes the weighted sum


def test_safetensors_source(tmp_path):
    st = pytest.importorskip("safetensors.torch")
    t = {k: v for k, v in mixed_tensors().items() if k != "head.weight" and v.numel()}
    st.save_file({k: v for k, v in list(t.items())[:5]}, str(tmp_path / "a.safetensors"))
    st.save_file({k: v for k, v in list(t.items())[5:]}, str(tmp_path / "b.safetensors"))
    m = build_manifest(__import__("paramplane.manifest", fromlist=["x"]).checkpoint_source(str(tmp_path)), ties=[("emb.weight", "head.weight")])
    ref = build_manifest(t, ties=[("emb.weight", "head.weight")])
    assert {n: (s.dtype, s.shape, s.sha256) for n, s in m.tensors.items()} == {n: (s.dtype, s.shape, s.sha256) for n, s in ref.tensors.items()}
    assert m.aliases == {"head.weight": "emb.weight"}                      # every tensor keeps the dtype its file records
