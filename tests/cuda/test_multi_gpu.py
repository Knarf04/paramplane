"""Tests on several physical GPUs (pytest --cuda; skipped with fewer than two). Owners are on distinct devices, so the transfers between
owners are real cross-device copies and device routing is by real GPU UUIDs."""
import os
import subprocess
import sys
import threading
import time

import pytest
import torch

from paramplane import Client, Placement, Service, status
from paramplane.adapters import bamba_stepping, module, prefix_units
from paramplane.errors import CapacityExceeded, IdentityMismatch
from paramplane.placement import auto

from models import MIXED_UNITS, TIES, UNITS, TinyLM, big_tensors, mixed_tensors, stall, tiny_bamba, tiny_lm

pytestmark = pytest.mark.cuda
N = torch.cuda.device_count() if torch.cuda.is_available() else 0
needs2 = pytest.mark.skipif(N < 2, reason="needs two GPUs")
needs3 = pytest.mark.skipif(N < 3, reason="needs three GPUs")
VARIANTS = [("param", "event"), ("flat", "event"), ("param", "sync"), ("flat", "sync"), ("packed", "event"), ("packed", "sync"), ("range", "event"), ("range", "sync")]


def _has_nvshmem():
    from paramplane.backends import transport_available
    return transport_available("nvshmem") is None


# every sharded test runs on both transfer backends; the NVSHMEM cases are skipped where its bindings are not installed
BACKENDS = ["peer", pytest.param("nvshmem", marks=pytest.mark.skipif(not _has_nvshmem(), reason="needs the nvshmem4py bindings"))]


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
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: f"{v[0]}-{v[1]}")
@pytest.mark.parametrize("n_owners", sorted({2, min(N, 3), N} - {0, 1}))
def test_sharded_across_real_gpus(endpoint, n_owners, variant, backend):
    t = mixed_tensors()
    devs = [f"cuda:{i}" for i in range(n_owners)]
    pl = Placement.sharded_stream(devs, backend=backend, slots=2, layout=variant[0], delivery=variant[1], **({"min_shard_bytes": 64} if variant[0] == "param" else {}))      # 64: also these small tensors are split
    with Service.from_checkpoint(t, pl, units=prefix_units(MIXED_UNITS)).start(endpoint) as svc:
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
        payload = sum(s.nbytes for s in man.tensors.values())
        pad = sum(s.nbytes // (s.shape[0] if s.shape else 1) for s in man.tensors.values() if s.nbytes) * n_owners if variant[0] == "packed" else 0
        assert payload <= sum(o["source_bytes"] for o in st) <= payload + pad + 64 * n_owners * (len(man.tensors) + 1) and all(o["verify"]["intact"] for o in st)
        assert all(o["layout"]["kind"] == variant[0] and o["delivery"] == variant[1] and o["transport"]["name"] == backend and o["transport"]["one_sided"] for o in st)
        assert variant[0] == "flat" or all(b > 0 for b in st[-1]["bytes_from"][:min(n_owners, 3)])   # per-parameter shards: bytes came from several owners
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
    assert svc.exitcodes == [0] * n_owners                                 # also the collective teardown of the transfer backend ended normally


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
    assert p.placement.mode == "sharded_stream" and p.layout["kind"] == "param" and sum(p.layout["payload_bytes"]) == sum(s.nbytes for s in m.tensors.values())
    p = auto(m, devs, modes=("sharded_stream",), layout="flat", delivery="sync")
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


# ---------------------------------------------------------------------------------------------- event delivery across devices
def big_service(endpoint, devs, slots=2, layout="param", delivery="event", backend="peer", **options):
    pl = Placement.sharded_stream(devs, backend=backend, slots=slots, layout=layout, delivery=delivery)
    return Service.from_checkpoint(big_tensors(), pl, units=prefix_units(["layers.*"]), options=options).start(endpoint)


@needs2
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("layout", ["param", "flat", "packed", "range"])
def test_cross_device_transfer_is_published_first_and_read_after_it_completes(endpoint, layout, backend):
    """The copies come from another GPU. The lease is handed out while they are stalled; the reader's work is ordered after them
    on its own device; nothing synchronizes a device on the way."""
    t = big_tensors()
    with big_service(endpoint, ["cuda:0", "cuda:1"], layout=layout, backend=backend, stall_ops=60):
        with Client.connect(endpoint, device="cuda:1") as c:
            with c.use("layers.0") as w:
                w["layers.0.w"].sum().item()                                   # start-up of the owner's libraries: not judged
            syncs = status(endpoint)["owners"][1]["device_syncs"]
            pending = c.stats["ready_pending"]
            got = {}
            for u in ("layers.3", "layers.1", "layers.4"):
                with c.use(u) as w:
                    got[u] = (w[u + ".w"].clone(), w[u + ".b"].clone())
            assert c.stats["device_syncs"] == 0 and c.stats["ready_pending"] - pending >= 2
            st = status(endpoint)["owners"]
            assert st[1]["published_pending"] >= 2 and st[1]["device_syncs"] == syncs
            torch.cuda.synchronize("cuda:1")
            for u, (w_, b_) in got.items():
                assert w_.device.index == 1 and same(w_, t[u + ".w"]) and same(b_, t[u + ".b"]), u
            st = status(endpoint, verify=True, full=True)["owners"]
            assert st[1]["bytes_from"][0] > 0 and st[1]["peer_bytes"] > 0 and st[0]["transfers"] == 0 and all(o["verify"]["intact"] for o in st)


@needs2
@pytest.mark.parametrize("layout", ["param", "packed", "range"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_cross_device_overwrite_follows_a_delayed_reader(endpoint, backend, layout):
    t = big_tensors()
    with big_service(endpoint, ["cuda:0", "cuda:1"], slots=1, backend=backend, layout=layout):
        with Client.connect(endpoint, device="cuda:1") as c:
            side = torch.cuda.Stream(device="cuda:1")
            got = []
            for u in ("layers.0", "layers.1", "layers.2"):
                with c.use(u, streams=[side]) as w:
                    keep = stall(side, 40, "cuda:1")
                    with torch.cuda.stream(side):
                        got.append((u, w[u + ".w"].clone()))
            with c.use("layers.5") as w:
                last = w["layers.5.w"].clone()
            assert c.stats["device_syncs"] == 0
            torch.cuda.synchronize("cuda:1")
            assert all(same(v, t[u + ".w"]) for u, v in got) and same(last, t["layers.5.w"])
            st = status(endpoint)["owners"][1]
            assert st["deferred_fills"] >= 2 and st["quarantined_slots"] == 0


@needs3
@pytest.mark.parametrize("layout", ["param", "packed", "range"])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("delivery", ["event", "sync"])
def test_independent_schedules_with_an_idle_source_owner(endpoint, delivery, backend, layout):
    """DESIGN.md §17.4: owner 0 and owner 1 serve workers that walk different unit sequences at different rates; owner 2 has no
    worker and only supplies its shards. No owner acts for another owner's request and no request order is shared."""
    t = big_tensors(layers=12)
    pl = Placement.sharded_stream(["cuda:0", "cuda:1", "cuda:2"], backend=backend, slots=2, delivery=delivery, layout=layout)
    with Service.from_checkpoint(t, pl, units=prefix_units(["layers.*"])).start(endpoint) as svc:
        units = list(svc.manifest.units)
        errs, seen = [], {0: [], 1: []}
        go = threading.Barrier(2)

        def worker(rank, order, pause):
            try:
                dev = f"cuda:{rank}"
                with Client.connect(endpoint, device=dev) as c:
                    for u in order[:2]:                                         # the first transfers of an owner pay for its start-up: not judged
                        with c.use(u) as w:
                            w[u + ".b"].sum().item()
                    go.wait(timeout=60)                                         # both attached and warm: they run at the same time from here
                    for k, u in enumerate(order):
                        with c.use(u, hint=order[(k + 1) % len(order)]) as w:
                            x = w[u + ".w"].clone()
                        assert same(x, t[u + ".w"])                             # checked on the host: also paces this worker
                        seen[rank].append((time.time(), u))
                        time.sleep(pause)
            except Exception as e:                                             # pragma: no cover
                errs.append((rank, repr(e)))

        a = threading.Thread(target=worker, args=(0, units * 3, 0.003))                        # faster, forwards
        b = threading.Thread(target=worker, args=(1, list(reversed(units)) + units[::2], 0.01))   # slower, another sequence
        a.start(); b.start(); a.join(); b.join()
        assert not errs, errs
        st = status(endpoint, verify=True, full=True)["owners"]
        assert all(o["verify"]["intact"] for o in st) and st[2]["sessions_total"] == 0 and st[2]["transfers"] == 0      # the idle owner did nothing per request
        assert st[0]["bytes_from"][2] > 0 and st[1]["bytes_from"][2] > 0 and st[0]["bytes_from"][1] > 0 and st[1]["bytes_from"][0] > 0
        assert st[0]["transfers"] >= len(units) and st[1]["transfers"] >= len(units)
        both = sorted([(ts, 0, u) for ts, u in seen[0]] + [(ts, 1, u) for ts, u in seen[1]])
        assert any(x[1] != y[1] and x[2] != y[2] for x, y in zip(both, both[1:])), str({r: (len(v), round(v[0][0] - both[0][0], 3), round(v[-1][0] - both[0][0], 3)) for r, v in seen.items() if v})   # interleaved in time, on different units
        assert st[0]["pool"]["leases"] == 0 and st[1]["pool"]["leases"] == 0 and all(o["quarantined_slots"] == 0 for o in st)


@needs2
@pytest.mark.skipif(not _has_nvshmem(), reason="needs the nvshmem4py bindings")
def test_nvshmem_workers_models_and_clean_teardown(endpoint, tmp_path, capfd):
    """Workers are ordinary processes outside the NVSHMEM job: they map slots through CUDA IPC as with the peer backend. A model
    run on shards gathered by NVSHMEM gives the logits of a private copy; the owners leave the job together and exit normally."""
    ref = tiny_lm()
    ids = torch.randint(0, 37, (2, 11), generator=torch.Generator().manual_seed(3))
    want = ref(ids)
    n = min(N, 4)
    devs = [f"cuda:{i}" for i in range(n)]
    pl = Placement.sharded_stream(devs, backend="nvshmem", slots=2, min_shard_bytes=64)
    with Service.from_checkpoint(ref.state_dict(), pl, units=prefix_units(UNITS), ties=TIES).start(endpoint) as svc:
        assert svc.cohort["backend"] == "nvshmem" and len({d.source_bytes for d in svc.plan.devices}) == 1      # symmetric: the same allocation on every owner
        outs = [str(tmp_path / f"n{i}.pt") for i in range(2 * n)]
        procs = [spawn(endpoint, svc.manifest.identity, o, devs[i % n], passes=3) for i, o in enumerate(outs)]   # two workers per owner
        assert [p.wait(timeout=300) for p in procs] == [0] * len(procs)
        for i, o in enumerate(outs):
            r = torch.load(o)
            assert r["mode"] == "sharded_stream" and r["rank"] == i % n and float((r["logits"] - want).abs().max()) < 1e-5
        st = status(endpoint, verify=True, full=True)["owners"]
        assert all(o["verify"]["intact"] and o["pool"]["leases"] == 0 and o["peer_bytes"] > 0 and o["quarantined_slots"] == 0 and o["transport"]["name"] == "nvshmem" for o in st)
    assert svc.exitcodes == [0] * n
    err = capfd.readouterr().err
    assert "Producer process has been terminated" not in err and "aborting" not in err and "cuda failed" not in err, err[-800:]
    with pytest.raises(Exception):
        resolveable = Placement.sharded_stream([devs[0], devs[0]], backend="nvshmem", allow_shared_device=True)
        Service.from_checkpoint(ref.state_dict(), resolveable, units=prefix_units(UNITS), ties=TIES)        # one PE per physical GPU: refused, not attempted
