"""Tests on several physical GPUs (pytest --cuda; skipped with fewer than two). Owners are on distinct devices, so the transfers between
owners are real cross-device copies and device routing is by real GPU UUIDs."""
import os
import subprocess
import sys
import threading

import pytest
import torch

from paramplane import Client, Placement, Service, status
from paramplane.adapters import bamba_stepping, module, prefix_units
from paramplane.errors import CapacityExceeded, IdentityMismatch
from paramplane.placement import auto

from models import MIXED_UNITS, TIES, UNITS, TinyLM, mixed_tensors, tiny_bamba, tiny_lm

pytestmark = pytest.mark.cuda
N = torch.cuda.device_count() if torch.cuda.is_available() else 0
needs2 = pytest.mark.skipif(N < 2, reason="needs two GPUs")


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.cpu(), b.cpu())


WORKER = """
import sys, torch
sys.path.insert(0, sys.argv[3])
from paramplane import Client
from paramplane.adapters import module
from paramplane.adapters.module import empty_parameters
from models import TinyLM
def factory():
    with empty_parameters():
        return TinyLM()
dev = sys.argv[6]
ids = torch.randint(0, 37, (2, 11), generator=torch.Generator().manual_seed(3)).to(dev)
with Client.connect(sys.argv[1], device=dev, expected_checkpoint=sys.argv[2]) as c:
    m = c.wrap(module(factory), prefetch_depth=1)
    out = [m(ids) for _ in range(int(sys.argv[4]))]
    other = [torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count()) if i != torch.device(c.device).index]
    torch.save({"logits": out[-1].cpu(), "rank": c.owner["rank"], "owner_uuid": c.owner["device_identity"], "mode": c.mode, "device": c.device,
                "allocated_on_other_gpus": sum(other), "visible": torch.cuda.device_count()}, sys.argv[5])
"""


def spawn(endpoint, identity, out, device, passes=3, visible=None):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    if visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible
    return subprocess.Popen([sys.executable, "-c", WORKER, endpoint, identity, os.path.dirname(os.path.dirname(__file__)), str(passes), out, device], env=env)


@needs2
def test_replicated_on_real_gpus(endpoint, tmp_path):
    ref = tiny_lm()
    ids = torch.randint(0, 37, (2, 11), generator=torch.Generator().manual_seed(3))
    want = ref(ids)
    devs = [f"cuda:{i}" for i in range(min(N, 4))]
    with Service.from_checkpoint(ref.state_dict(), Placement.replicated(devs), ties=TIES).start(endpoint) as svc:
        owners = status(endpoint, verify=True, full=True)["owners"]
        assert len({o["device_identity"] for o in owners}) == len(devs) and all(o["verify"]["intact"] and o["source_bytes"] == svc.manifest.total_bytes for o in owners)
        outs = [str(tmp_path / f"w{i}.pt") for i in range(len(devs) + 1)]
        procs = [spawn(endpoint, svc.manifest.identity, outs[i], d) for i, d in enumerate(devs)]
        procs.append(spawn(endpoint, svc.manifest.identity, outs[-1], "cuda:0", visible="1"))     # this worker sees only physical GPU 1, as its cuda:0
        assert [p.wait(timeout=300) for p in procs] == [0] * len(procs)
        res = [torch.load(o) for o in outs]
        for i, r in enumerate(res[:-1]):
            assert r["rank"] == i and r["owner_uuid"] == owners[i]["device_identity"] and r["allocated_on_other_gpus"] == 0
            assert float((r["logits"] - want).abs().max()) < 1e-5
        assert res[-1]["visible"] == 1 and res[-1]["rank"] == 1 and res[-1]["owner_uuid"] == owners[1]["device_identity"]   # routed by UUID, not by ordinal
        assert float((res[-1]["logits"] - want).abs().max()) < 1e-5
        with Client.connect(endpoint, device="cuda:0") as a, Client.connect(endpoint, device="cuda:1") as b:
            wa, wb = a.resident(), b.resident()
            assert all(wa[n].device.index == 0 and wb[n].device.index == 1 and same(wa[n], wb[n]) for n in wa)
            assert a.verify(full=True) and b.verify(full=True)
        if N > len(devs):
            with pytest.raises(IdentityMismatch):
                Client.connect(endpoint, device=f"cuda:{len(devs)}")       # a GPU without an owner: never bound to another device's copy


@needs2
@pytest.mark.parametrize("n_owners", sorted({2, min(N, 3), N} - {0, 1}))
def test_sharded_across_real_gpus(endpoint, n_owners):
    t = mixed_tensors()
    devs = [f"cuda:{i}" for i in range(n_owners)]
    with Service.from_checkpoint(t, Placement.sharded_stream(devs, slots=2), units=prefix_units(MIXED_UNITS)).start(endpoint) as svc:
        man = svc.manifest
        last = devs[-1]
        with Client.connect(endpoint, device=last) as c:                   # only the last owner has a worker: every other owner is idle
            for order in (list(man.units), list(reversed(man.units))):
                for i, unit in enumerate(order):
                    with c.use(unit) as w:
                        assert all(v.device.index == n_owners - 1 for v in w.values() if v.numel()) and not c.verify_unit(w)   # exact bytes on this GPU
                        assert all(same(w[n], t[n]) for n in w)
                        c.prefetch(order[(i + 1) % len(order)])
        st = status(endpoint, verify=True, full=True)["owners"]
        assert sum(o["source_bytes"] for o in st) == man.total_bytes and all(o["verify"]["intact"] for o in st)
        assert all(o["sessions_total"] == 0 and o["bytes_transferred"] == 0 for o in st[:-1])      # peers did nothing per request
        assert st[-1]["peer_bytes"] > 0 and st[-1]["pool"]["prefetch_used"] > 0                    # bytes came across devices
        errs = []

        def reader(dev, order):                                            # every owner serves its own worker, each in a different order, at once
            try:
                with Client.connect(endpoint, device=dev) as c:
                    for _ in range(3):
                        for unit in order:
                            with c.use(unit) as w:
                                assert not c.verify_unit(w) and all(same(w[n], t[n]) for n in w)
            except Exception as e:                                         # pragma: no cover
                errs.append((dev, repr(e)))

        units = list(man.units)
        th = [threading.Thread(target=reader, args=(d, units[i % len(units):] + units[:i % len(units)])) for i, d in enumerate(devs)]
        [x.start() for x in th]; [x.join() for x in th]
        assert not errs
        st = status(endpoint, verify=True)["owners"]
        assert all(o["verify"]["intact"] and o["pool"]["leases"] == 0 and o["peer_bytes"] > 0 for o in st)


@needs2
def test_streaming_workers_on_two_gpus_and_bamba(endpoint, tmp_path):
    ref = tiny_lm()
    ids = torch.randint(0, 37, (2, 11), generator=torch.Generator().manual_seed(3))
    want = ref(ids)
    pl = Placement.sharded_stream(["cuda:0", "cuda:1"], slots=2)
    with Service.from_checkpoint(ref.state_dict(), pl, units=prefix_units(UNITS), ties=TIES).start(endpoint) as svc:
        outs = [str(tmp_path / f"s{i}.pt") for i in range(6)]
        procs = [spawn(endpoint, svc.manifest.identity, o, f"cuda:{i % 2}", passes=4) for i, o in enumerate(outs)]     # three streaming workers per GPU, two slots each
        assert [p.wait(timeout=300) for p in procs] == [0] * 6
        for i, o in enumerate(outs):
            r = torch.load(o)
            assert r["mode"] == "sharded_stream" and r["rank"] == i % 2 and float((r["logits"] - want).abs().max()) < 1e-5
        st = status(endpoint, verify=True, full=True)["owners"]
        assert all(o["verify"]["intact"] and o["pool"]["leases"] == 0 and o["peer_bytes"] > 0 and o["quarantined_slots"] == 0 for o in st)
    pytest.importorskip("transformers"); pytest.importorskip("mamba_ssm")
    ref16, cfg = tiny_bamba(torch.float16)
    ckpt = {k: v.clone() for k, v in ref16.state_dict().items()}
    adapter = bamba_stepping(cfg)
    tok = torch.randint(0, 512, (640,), generator=torch.Generator().manual_seed(7)).tolist()
    res = {}
    for name, placement in (("resident", Placement.replicated(["cuda:0", "cuda:1"])), ("sharded", Placement.sharded_stream(["cuda:0", "cuda:1"], slots=2))):
        with Service.from_checkpoint(ckpt, placement, units=adapter.units).start(endpoint):
            with Client.connect(endpoint, device="cuda:1") as c:
                model = c.wrap(adapter, execution="fp32_reference", prefetch_depth=1)
                res[name] = (model.stepper().consume(tok, "all").cpu(), model.stepper(rope=model.yarn(8.0, 64)).consume(tok, "all").cpu(), model.generate(tok[:200], eos=None, max_new=12)["ids"])
    assert torch.equal(res["resident"][0], res["sharded"][0]) and torch.equal(res["resident"][1], res["sharded"][1]) and res["resident"][2] == res["sharded"][2]
    assert float((res["resident"][0] - res["resident"][1]).abs().max()) > 1e-3     # weights streamed from two GPUs give the logits of a full local copy, bit for bit


@needs2
def test_planner_on_real_devices():
    from paramplane import build_manifest
    m = build_manifest(mixed_tensors(), units=prefix_units(MIXED_UNITS))
    devs = [f"cuda:{i}" for i in range(min(N, 2))]
    p = auto(m, devs)
    assert p.placement.mode == "replicated" and len({d.identity for d in p.devices}) == 2 and all(d.identity.startswith("GPU-") and d.free_bytes > 0 for d in p.devices)
    free = min(d.free_bytes for d in p.devices)
    p = auto(m, devs, modes=("sharded_stream",))
    assert p.placement.mode == "sharded_stream" and sum(d.source_bytes for d in p.devices) == m.total_bytes
    with pytest.raises(CapacityExceeded) as e:
        auto(m, devs, worker_bytes_per_device=free + 1)                    # the declared worker budget does not fit: no mode is invented
    assert "replicated" in str(e.value) and "sharded_stream" in str(e.value)
    uu = [d.identity for d in auto(m, devs).devices]
    assert auto(m, uu).placement.mode == "replicated"                      # devices may be named by UUID


@needs2
@pytest.mark.parametrize("n_owners", sorted({2, min(N, 4)} - {0, 1}))
def test_clean_teardown_across_real_gpus(endpoint, tmp_path, capfd, n_owners):
    """Owners on different GPUs map each other's source ranges; a coordinated stop must release those mappings before any owner exits."""
    ref = tiny_lm()
    devs = [f"cuda:{i}" for i in range(n_owners)]
    with Service.from_checkpoint(ref.state_dict(), Placement.sharded_stream(devs, slots=2), units=prefix_units(UNITS), ties=TIES).start(endpoint) as svc:
        outs = [str(tmp_path / f"t{i}.pt") for i in range(n_owners)]
        procs = [spawn(endpoint, svc.manifest.identity, o, d, passes=2) for o, d in zip(outs, devs)]
        assert [p.wait(timeout=300) for p in procs] == [0] * n_owners
        assert all(o["peer_bytes"] > 0 for o in status(endpoint)["owners"])
    err = capfd.readouterr().err
    assert "Producer process has been terminated" not in err, err[-600:]
