"""GPU tests (opt in: pytest --cuda). One GPU is enough: 'two owners' share the physical device through allow_shared_device, which
exercises the whole sharded path (CUDA handles between owners, slot export to workers) but not a cross-device copy."""
import json
import os
import subprocess
import sys

import pytest
import torch

from paramplane import Client, Placement, Service, private_reference, status
from paramplane.adapters import bamba_stepping, huggingface, module, prefix_units
from paramplane.adapters.module import empty_parameters

from models import MIXED_UNITS, TIES, UNITS, TinyLM, mixed_tensors, tiny_bamba, tiny_lm

pytestmark = pytest.mark.cuda
DEV = "cuda:0"


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.cpu(), b.cpu())


WORKER = """
import json, sys, torch
sys.path.insert(0, sys.argv[3])
from paramplane import Client
from paramplane.adapters import module
from paramplane.adapters.module import empty_parameters
from models import TinyLM
def factory():
    with empty_parameters():
        return TinyLM()
ids = torch.randint(0, 37, (2, 11), generator=torch.Generator().manual_seed(3)).cuda()
base = torch.cuda.memory_allocated()
with Client.connect(sys.argv[1], device="cuda:0", expected_checkpoint=sys.argv[2]) as c:
    w = c.resident() if not c.streaming else None
    before = torch.cuda.memory_allocated() - base
    del w
    m = c.wrap(module(factory))
    out = [m(ids) for _ in range(int(sys.argv[4]))]
    torch.save({"logits": out[-1].cpu(), "allocated_for_weights": before, "peak": torch.cuda.max_memory_allocated(), "intact": c.streaming or c.verify(full=True),
                "calls": int(m.module.calls), "mode": c.mode}, sys.argv[5])
"""


def run_workers(endpoint, identity, n, tmp_path, passes=3):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    outs = [str(tmp_path / f"w{i}.pt") for i in range(n)]
    procs = [subprocess.Popen([sys.executable, "-c", WORKER, endpoint, identity, os.path.dirname(os.path.dirname(__file__)), str(passes), o], env=env) for o in outs]
    assert [p.wait(timeout=300) for p in procs] == [0] * n
    return [torch.load(o) for o in outs]


def test_independent_workers_share_one_gpu_copy(endpoint, tmp_path):
    ref = tiny_lm().cuda()
    ids = torch.randint(0, 37, (2, 11), generator=torch.Generator().manual_seed(3)).cuda()
    want = ref(ids).cpu()
    with Service.from_checkpoint(ref.state_dict(), Placement.shared_resident(DEV), ties=TIES).start(endpoint) as svc:
        res = run_workers(endpoint, svc.manifest.identity, 3, tmp_path)
        for r in res:
            assert r["allocated_for_weights"] == 0                         # mapping the checkpoint allocates nothing in the worker
            assert r["intact"] and r["calls"] == 3 and r["mode"] == "shared_resident"
            assert float((r["logits"] - want).abs().max()) < 1e-5          # separate processes: equal up to the GPU library's 1e-7-level variation
        st = status(endpoint, verify=True, full=True)["owners"][0]
        assert st["verify"]["intact"] and st["sessions"] == 0 and st["sessions_total"] == 3 and st["device_identity"].startswith("GPU-")
        with Client.connect(endpoint, device=DEV) as c:
            w, (priv, _) = c.resident(), private_reference(ref.state_dict(), device=DEV, ties=TIES)
            assert all(same(w[n], priv[n]) and w[n].is_cuda for n in w)
            m = c.wrap(module(lambda: TinyLM()))
            assert torch.equal(m(ids).cpu(), want)                         # one process: identical to the private model, bit for bit


def test_sharded_owners_on_one_gpu(endpoint, tmp_path):
    t = mixed_tensors()
    pl = Placement.sharded_stream([DEV, DEV], slots=2, allow_shared_device=True)
    with Service.from_checkpoint(t, pl, units=prefix_units(MIXED_UNITS)).start(endpoint) as svc:
        with Client.connect(endpoint, device=DEV) as c:
            for order in (list(svc.manifest.units), list(reversed(svc.manifest.units))):
                for unit in order:
                    with c.use(unit) as w:
                        assert all(v.is_cuda for v in w.values() if v.numel()) and not c.verify_unit(w)      # exact bytes, checked on the GPU
                        assert all(same(w[n], t[n]) for n in w)
                        c.prefetch(order[(order.index(unit) + 1) % len(order)])
            st = status(endpoint, verify=True, full=True)["owners"]
            assert all(o["verify"]["intact"] for o in st) and st[0]["peer_bytes"] > 0 and st[0]["pool"]["prefetch_used"] > 0
    ref = tiny_lm().cuda()
    ids = torch.randint(0, 37, (2, 11), generator=torch.Generator().manual_seed(3)).cuda()
    want = ref(ids).cpu()
    with Service.from_checkpoint(ref.state_dict(), pl, units=prefix_units(UNITS), ties=TIES).start(endpoint) as svc:
        res = run_workers(endpoint, svc.manifest.identity, 3, tmp_path)   # three streaming workers on two slots
        assert all(r["mode"] == "sharded_stream" and float((r["logits"] - want).abs().max()) < 1e-5 for r in res)
        pool = status(endpoint)["owners"][0]["pool"]
        assert pool["leases"] == 0 and all(s["state"] == "FREE" for s in pool["slots"])


def test_bamba_stepping_adapter(endpoint):
    pytest.importorskip("transformers"); pytest.importorskip("mamba_ssm")
    ref16, cfg = tiny_bamba(torch.float16)
    ckpt = {k: v.clone() for k, v in ref16.state_dict().items()}
    ref32 = tiny_bamba(torch.float16)[0].float().cuda()                    # the stored half values in an fp32 module: the reference arithmetic
    ids = torch.randint(0, 512, (640,), generator=torch.Generator().manual_seed(7)).tolist()
    with torch.no_grad():
        own = ref32(torch.tensor(ids, device="cuda")[None]).logits[0].float().cpu()
    adapter = bamba_stepping(cfg)
    results = {}

    def arms(model):
        slow = type("Slow", (), {"__init__": lambda s, inner: setattr(s, "_inner", inner), "__getattr__": lambda s, n: getattr(s._inner, n),
                                 "embed": lambda s, i: s._inner.embed(i), "scan": lambda s, x, dt, A, B, C, init: s._inner.scan(x, dt * 0.02, A, B, C, init)})
        return {"native": model.stepper().consume(ids, "all").cpu(), "yarn": model.stepper(rope=model.yarn(8.0, 64)).consume(ids, "all").cpu(),
                "slowed": model.stepper(outer=slow(model)).consume(ids, "all").cpu(), "odd-blocks": model.stepper(block=37).consume(ids, "all").cpu(),
                "generated": model.generate(ids[:200], eos=None, max_new=12)["ids"]}

    for name, pl in (("resident", Placement.shared_resident(DEV)), ("sharded", Placement.sharded_stream([DEV, DEV], slots=2, allow_shared_device=True))):
        with Service.from_checkpoint(ckpt, pl, units=adapter.units).start(endpoint) as svc:
            assert {s.dtype for s in svc.manifest.tensors.values()} == {"float16"}             # every tensor as stored
            with Client.connect(endpoint, device=DEV) as c:
                model = c.wrap(adapter, execution="fp32_reference", prefetch_depth=1)
                results[name] = arms(model)
                assert name == "sharded" or c.verify(full=True)
            with Client.connect(endpoint, device=DEV) as c:
                results[name + "-depth0"] = arms(c.wrap(adapter, execution="fp32_reference", prefetch_depth=0))
            with Client.connect(endpoint, device=DEV) as c:                                   # an ambient autocast must not change fp32_reference execution
                model = c.wrap(adapter, execution="fp32_reference")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    cast = model.stepper().consume(ids, "all")
                assert cast.dtype == torch.float32 and torch.equal(cast.cpu(), results[name]["native"])
    r = results["resident"]
    d = float((r["native"] - own).abs().max())
    assert d < 1e-3 and float((r["native"].argmax(-1) == own.argmax(-1)).float().mean()) > 0.995       # the model's own fp32 forward
    assert float((r["odd-blocks"] - r["native"]).abs().max()) < 1e-3                                  # any block partition
    assert float((r["yarn"] - r["native"]).abs().max()) > 1e-3 and float((r["slowed"] - r["native"]).abs().max()) > 1e-4   # the arms differ
    for other in ("resident-depth0", "sharded", "sharded-depth0"):                                    # one process: bit for bit, however the weights arrive
        for arm in ("native", "yarn", "slowed", "odd-blocks"):
            assert torch.equal(results[other][arm], r[arm]), (other, arm)
        assert results[other]["generated"] == r["generated"]


def test_huggingface_adapter_runs_the_models_own_forward(endpoint):
    pytest.importorskip("transformers"); pytest.importorskip("mamba_ssm")
    from transformers import BambaForCausalLM
    ref, cfg = tiny_bamba(torch.float32)
    ref = ref.cuda()
    ids = torch.randint(0, 512, (1, 96), generator=torch.Generator().manual_seed(5)).cuda()
    with torch.no_grad():
        want = ref(ids).logits.cpu()
    with Service.from_checkpoint({k: v.cpu() for k, v in ref.state_dict().items()}, Placement.shared_resident(DEV)).start(endpoint):
        with Client.connect(endpoint, device=DEV) as c:
            before = torch.cuda.memory_allocated()
            m = c.wrap(huggingface(cfg, BambaForCausalLM), execution="model")
            assert torch.cuda.memory_allocated() - before < 1 << 20            # only the private position buffers, no weight copy
            got = m(ids).logits.cpu()
            assert float((got - want).abs().max()) < 1e-4


WARNING = "Producer process has been terminated"


def test_clean_teardown_leaves_no_ipc_lifetime_warning(endpoint, tmp_path, capfd):
    """A producer must not exit while a consumer still maps its memory (the CUDA runtime prints a warning when it does). Covers worker
    processes that end normally, a model still referenced when its session closes, and two owners that map each other."""
    ref = tiny_lm().cuda()
    ids = torch.randint(0, 37, (2, 11), generator=torch.Generator().manual_seed(3)).cuda()
    with Service.from_checkpoint(ref.state_dict(), Placement.shared_resident(DEV), ties=TIES).start(endpoint) as svc:
        run_workers(endpoint, svc.manifest.identity, 2, tmp_path, passes=1)
        c = Client.connect(endpoint, device=DEV)
        kept = c.wrap(module(lambda: TinyLM()))                              # the caller keeps the model object past close()
        kept(ids)
        c.close()
    assert kept.module.embed.weight is None                                  # closing the session unbound it
    pl = Placement.sharded_stream([DEV, DEV], slots=2, allow_shared_device=True)
    with Service.from_checkpoint(ref.state_dict(), pl, units=prefix_units(UNITS), ties=TIES).start(endpoint) as svc:
        run_workers(endpoint, svc.manifest.identity, 2, tmp_path, passes=1)
        with Client.connect(endpoint, device=DEV) as c:
            c.wrap(module(lambda: TinyLM()))(ids)
    err = capfd.readouterr().err
    assert WARNING not in err, err[-600:]
