"""The generic nn.Module adapter on the host-memory backend: resident and streaming parity with a private model, private state,
refused operations."""
import pytest
import torch

from paramplane import Client, Placement, Service, status
from paramplane.adapters import empty_parameters, module, prefix_units
from paramplane.errors import UnsupportedModel, UnsupportedPrecision

from models import TIES, UNITS, DirectAccess, TinyLM, tiny_lm


def checkpoint(model):
    return {k: v for k, v in model.state_dict().items()}


def skeleton(cls=TinyLM):
    def factory():
        with empty_parameters():                                           # no parameter is allocated or initialised in the worker
            return cls()
    return factory


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("placement,device", [(Placement.shared_resident("cpu"), "cpu"), (Placement.replicated(["cpu:0", "cpu:1"]), "cpu:1"),
                                              (Placement.sharded_stream(["cpu:0", "cpu:1"], slots=2), "cpu:1"), (Placement.sharded_stream(["cpu:0", "cpu:1", "cpu:2"], slots=3), "cpu:0")])
def test_parity_with_a_private_model(endpoint, placement, device, dtype):
    ref = tiny_lm(dtype=dtype)
    ids = torch.randint(0, 37, (2, 11), generator=torch.Generator().manual_seed(3))
    want = ref(ids)
    with Service.from_checkpoint(checkpoint(ref), placement, units=prefix_units(UNITS), ties=TIES).start(endpoint) as svc:
        assert svc.manifest.aliases == {"head.weight": "embed.weight"}
        for depth in (0, 1):
            with Client.connect(endpoint, device=device) as c:
                m = c.wrap(module(skeleton()), execution="model", prefetch_depth=depth)
                out1, out2 = m(ids), m(ids)
                assert torch.equal(out1, want) and torch.equal(out2, want) and out1.dtype == dtype      # the model's own arithmetic, the stored dtype
                assert int(m.module.calls) == 2 and int(ref.calls) == 1                              # the mutable buffer is this worker's own
                if c.streaming:
                    assert list(m.module.parameters()) == [] and m.module.embed.weight is None        # nothing stays bound outside a call
                    pool = status(endpoint)["owners"][c.owner["rank"]]["pool"]
                    assert pool["leases"] == 0 and (depth == 0 or pool["prefetch_used"] > 0)             # depth one: the next boundary was fetched ahead
                else:
                    assert m.module.layers[0].scale.dtype == dtype and m.module.layers[0].scale.data_ptr() != c.resident()["layers.0.scale"].data_ptr()   # a stored buffer is a private copy unless declared immutable
                    assert m.module.embed.weight.data_ptr() == m.module.head.weight.data_ptr() == c.resident()["embed.weight"].data_ptr()   # no hidden copy; the tie holds
                m.close()


def test_two_workers_keep_private_state(endpoint):
    ref = tiny_lm()
    ids = torch.randint(0, 37, (1, 5), generator=torch.Generator().manual_seed(4))
    with Service.from_checkpoint(checkpoint(ref), Placement.shared_resident("cpu"), ties=TIES).start(endpoint):
        with Client.connect(endpoint, device="cpu") as a, Client.connect(endpoint, device="cpu") as b:
            ma, mb = a.wrap(module(skeleton())), b.wrap(module(skeleton()))
            for _ in range(3):
                ma(ids)
            mb(ids)
            assert int(ma.module.calls) == 3 and int(mb.module.calls) == 1
            for c, m in ((a, ma), (b, mb)):                                                              # each model reads the owner's memory: no hidden copy
                assert m.module.layers[1].fc1.weight.data_ptr() == c.resident()["layers.1.fc1.weight"].data_ptr()


def test_refused_operations(endpoint):
    ref = tiny_lm()
    ids = torch.randint(0, 37, (1, 5))
    with Service.from_checkpoint(checkpoint(ref), Placement.sharded_stream(["cpu:0", "cpu:1"], slots=2), units=prefix_units(UNITS), ties=TIES).start(endpoint):
        with Client.connect(endpoint, device="cpu:0") as c:
            with pytest.raises(UnsupportedPrecision):
                c.wrap(module(skeleton()), execution="fp32_reference")     # this adapter does not implement it: refused, not approximated
            m = c.wrap(module(skeleton()))
            for call in (lambda: m.module.to("cpu"), lambda: m.module.half(), lambda: m.module.float(), lambda: m.module.load_state_dict({}),
                         lambda: m.module.train(), lambda: m.module.requires_grad_(True), lambda: m.module.state_dict(), lambda: m.export_copy()):
                with pytest.raises(UnsupportedModel):
                    call()
            assert m.module.eval() is m.module
            with pytest.raises(UnsupportedModel):
                m(torch.zeros(1, 5, requires_grad=True))                   # inference only
            out = m(ids)
            with pytest.raises(RuntimeError):
                out.sum().backward()                                       # no graph exists
            with pytest.raises(UnsupportedModel):
                c.wrap(module(skeleton(), unit_modules={"embed": "nope"}))
        with Client.connect(endpoint, device="cpu:0") as c:
            bad = c.wrap(module(skeleton(DirectAccess)))                   # a parent that reads a child's weight outside the child's call
            with pytest.raises(UnsupportedModel) as e:
                bad(ids)
            assert "outside the call" in str(e.value)                      # fails on the unbound weight; never computes with a stale one
    with Service.from_checkpoint(checkpoint(ref), Placement.shared_resident("cpu"), ties=TIES).start(endpoint):
        with Client.connect(endpoint, device="cpu") as c:
            m = c.wrap(module(skeleton()))
            copy = m.export_copy()                                         # the explicit way to obtain weights: detached copies
            assert torch.equal(copy["embed.weight"], ref.embed.weight) and copy["embed.weight"].data_ptr() != m.module.embed.weight.data_ptr()
            with pytest.raises(UnsupportedModel):
                c.wrap(module(lambda: TinyLM(layers=4)))                   # a parameter the checkpoint does not have
            with pytest.raises(UnsupportedModel):
                c.wrap(module(lambda: TinyLM(layers=2)))                   # checkpoint tensors the model would silently ignore
            assert c.wrap(module(lambda: TinyLM(layers=2), strict=False)) is not None
            with pytest.raises(UnsupportedModel):
                c.wrap(module(lambda: TinyLM(d=8)))                        # another shape
