"""Owner / client / lifecycle through real processes and sockets, on the host-memory backend (no CUDA)."""
import os
import subprocess
import sys
import threading
import time

import pytest
import torch

from paramplane import Client, Placement, Service, private_reference, status, stop
from paramplane.adapters import prefix_units
from paramplane.errors import (BackendUnavailable, CapacityExceeded, IdentityMismatch, OwnerLost, ParamPlaneError, ProtocolError, StaleGeneration)

from models import MIXED_UNITS, mixed_tensors

UNITS = prefix_units(MIXED_UNITS)


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


def start(endpoint, placement, **options):
    return Service.from_checkpoint(mixed_tensors(), placement, units=UNITS, options=options).start(endpoint)


VARIANTS = [("param", "event"), ("flat", "sync"), ("packed", "event"), ("range", "event"), ("flat", "event"), ("param", "sync"), ("packed", "sync"), ("range", "sync")]


@pytest.fixture(params=VARIANTS[:4], ids=lambda v: f"{v[0]}-{v[1]}")
def variant(request):
    """The new default (per-parameter shards, event delivery) and the first version's path (byte ranges, synchronous)."""
    return request.param


@pytest.fixture(params=VARIANTS, ids=lambda v: f"{v[0]}-{v[1]}")
def every_variant(request):
    return request.param


def sharded(devices, variant, **kw):
    """A sharded placement of the test checkpoint; min_shard_bytes=64 makes the per-parameter layout split its (small) tensors."""
    return Placement.sharded_stream(devices, layout=variant[0], delivery=variant[1], **({"min_shard_bytes": 64} if variant[0] == "param" else {}), **kw)


def test_shared_resident(endpoint):
    t = mixed_tensors()
    with start(endpoint, Placement.shared_resident("cpu")) as svc:
        with Client.connect(endpoint, device="cpu", expected_checkpoint=svc.manifest.identity) as a, Client.connect(endpoint, device="cpu") as b:
            wa, wb = a.resident(), b.resident()
            assert all(same(wa[n], t[n]) for n in t) and a.verify(full=True)
            assert wa["emb.weight"].data_ptr() == wa["head.weight"].data_ptr()         # the tie is one memory
            wb["layers.1.b"][2] += 1.0                                                 # a write through one mapping (never done by the package) ...
            assert wa["layers.1.b"][2] == t["layers.1.b"][2] + 1.0                     # ... is in the other: the memory is shared
            assert not a.verify() and not status(endpoint, verify=True)["owners"][0]["verify"]["intact"]      # and both checks see it
            wb["layers.1.b"][2] -= 1.0
            assert a.verify(full=True) and status(endpoint, verify=True, full=True)["owners"][0]["verify"]["intact"]
            with a.use("layers.2") as w:                                               # the unit interface also works on resident weights
                assert same(w["layers.2.w"], t["layers.2.w"])
            assert a.prefetch("layers.3") is False
            rep = a.report()
            assert rep["mode"] == "shared_resident" and rep["checkpoint"] == svc.manifest.identity and "numeric" in rep
        with pytest.raises(StaleGeneration):
            a.resident()                                                               # a closed session hands out nothing
        with pytest.raises(IdentityMismatch):
            Client.connect(endpoint, device="cpu", expected_checkpoint="f" * 64)
        with pytest.raises(IdentityMismatch):
            Client.connect(endpoint, device="cpu:1")                                   # no owner on that device
    assert not os.path.exists(endpoint + ".json")
    with pytest.raises(OwnerLost):
        Client.connect(endpoint, device="cpu")


def test_replicated_routes_by_device(endpoint):
    t = mixed_tensors()
    with start(endpoint, Placement.replicated(["cpu:0", "cpu:1"])):
        with Client.connect(endpoint, device="cpu:0") as a, Client.connect(endpoint, device="cpu:1") as b:
            assert a.owner["rank"] == 0 and b.owner["rank"] == 1
            wa, wb = a.resident(), b.resident()
            assert all(same(wa[n], t[n]) and same(wb[n], t[n]) for n in t)
            assert wa["layers.0.w"].data_ptr() != wb["layers.0.w"].data_ptr()          # each device has its own copy
        with pytest.raises(IdentityMismatch):
            Client.connect(endpoint, device="cpu:2")                                   # never bound to another device's weights
        st = status(endpoint)
        assert [o["source_bytes"] for o in st["owners"]] == [st["cohort"]["checkpoint_bytes"]] * 2


def test_sharded_reconstruction_any_order_and_idle_owner(endpoint, every_variant):
    t = mixed_tensors()
    with start(endpoint, sharded(["cpu:0", "cpu:1", "cpu:2"], every_variant, slots=2)) as svc:
        man = svc.manifest
        with Client.connect(endpoint, device="cpu:2") as c:
            for order in (list(man.units), list(reversed(man.units)), ["layers.2", "emb", "layers.2", "head", "layers.0"]):
                for unit in order:
                    with c.use(unit) as w:
                        assert set(w) == set(man.units[unit]) and not c.verify_unit(w)
                        assert all(same(w[n], t[n]) for n in w)
            with c.use_many(["emb", "head"]) as w:                                     # tied names in two units: the same bytes in each
                assert same(w["emb"]["emb.weight"], w["head"]["head.weight"])
            with pytest.raises(ProtocolError):
                c.resident()
        st = status(endpoint, verify=True, full=True)["owners"]
        assert [o["sessions"] for o in st] == [0, 0, 0] and [o["pool"]["fills"] > 0 for o in st] == [False, False, True]
        assert st[0]["bytes_transferred"] == 0 and st[2]["peer_bytes"] > 0             # owners 0 and 1 did nothing per request (one-sided reads)
        assert all(o["verify"]["intact"] and o["layout"]["kind"] == every_variant[0] and o["delivery"] == every_variant[1] for o in st)
        payload = sum(s.nbytes for s in man.tensors.values())
        pad = sum(s.nbytes // (s.shape[0] if s.shape else 1) for s in man.tensors.values() if s.nbytes) * 3 if every_variant[0] == "packed" else 0
        assert payload <= sum(o["source_bytes"] for o in st) <= payload + pad + 64 * 3 * (len(man.tensors) + 1)   # every byte stored once; only padding on top
        assert (st[2]["staging_bytes"] > 0) == (every_variant[0] == "packed")
        assert sum(st[2]["bytes_from"]) == st[2]["bytes_transferred"] and all(b > 0 for b in st[2]["bytes_from"])     # this owner drew from every owner
        if every_variant[0] == "flat":
            assert sum(o["source_bytes"] for o in st) == man.total_bytes and [o["source_range"][0] for o in st] == sorted(o["source_range"][0] for o in st)
        else:
            assert all(o["source_range"] is None for o in st)
        with Client.connect(endpoint, device="cpu:0") as a, Client.connect(endpoint, device="cpu:1") as b:      # independent orders on two owners
            for ua, ub in zip(man.units, reversed(list(man.units))):
                with a.use(ua) as wa, b.use(ub) as wb:
                    assert all(same(wa[n], t[n]) for n in wa) and all(same(wb[n], t[n]) for n in wb)


def test_coalescing_and_repeated_generations(endpoint, variant):
    t = mixed_tensors()
    with start(endpoint, sharded(["cpu:0", "cpu:1"], variant, slots=2), fill_delay=0.15):
        errs, gens = [], []

        def reader(i):
            try:
                with Client.connect(endpoint, device="cpu:0") as c:
                    for _ in range(3):
                        with c.use("layers.1") as w:
                            assert same(w["layers.1.w"], t["layers.1.w"])
                            gens.append(next(iter(c._leases.values()))["generation"])
                            time.sleep(0.05)
            except Exception as e:                                                     # pragma: no cover
                errs.append(e)

        th = [threading.Thread(target=reader, args=(i,)) for i in range(4)]
        [x.start() for x in th]; [x.join() for x in th]
        assert not errs
        pool = status(endpoint)["owners"][0]["pool"]
        assert pool["coalesced"] > 0 and pool["fills"] < 12 and len(set(gens)) >= 1     # one transfer served several readers
        assert pool["leases"] == 0 and all(s["state"] == "FREE" for s in pool["slots"])


def test_bounded_pool_release_progress_and_atomic_sets(endpoint, variant):
    with start(endpoint, sharded(["cpu:0", "cpu:1"], variant, slots=2), acquire_timeout=5.0):
        with Client.connect(endpoint, device="cpu:1") as a, Client.connect(endpoint, device="cpu:1") as b:
            with pytest.raises(CapacityExceeded):
                with a.use_many(["emb", "head", "layers.0"]):                          # a working set larger than the pool is refused at once
                    pass
            got, held = [], [b.use("layers.3")]
            with a.use_many(["emb", "head"]):                                          # the pool is full
                th = threading.Thread(target=lambda: got.append(held[0].__enter__()))
                th.start(); time.sleep(0.3)
                assert not got                                                         # queued, not grown
                st = status(endpoint)["owners"][1]                                     # control stays live under backpressure
                assert st["pool"]["leases"] == 2
            th.join(timeout=10)                                                        # a's release let the queued demand in
            assert got and "layers.3.w" in got[0]
            with pytest.raises(CapacityExceeded):
                with a.use_many(["emb", "head"], timeout=0.5):                         # b still holds a slot: bounded wait, then a clear error
                    pass
            with a.use("emb"):
                with pytest.raises(CapacityExceeded):
                    with a.use("head"):                                                # nested use: b holds the other slot; no deadlock, a bounded error
                        pass


def test_prefetch_hint_cancel_and_demand_priority(endpoint, variant):
    t = mixed_tensors()
    with start(endpoint, sharded(["cpu:0", "cpu:1"], variant, slots=3), fill_delay=0.2):
        with Client.connect(endpoint, device="cpu:0") as c:
            t0 = time.time()
            with c.use("layers.0"):
                assert c.prefetch("layers.1") is True                                  # transferred while layers.0 is in use
                assert c.prefetch("layers.1") is True                                  # repeating a hint is harmless
                time.sleep(0.3)
            t1 = time.time()
            with c.use("layers.1") as w:
                assert time.time() - t1 < 0.15 and same(w["layers.1.w"], t["layers.1.w"])     # no second transfer: the prefetched generation
            pool = status(endpoint)["owners"][0]["pool"]
            assert pool["prefetch_used"] == 1 and pool["fills"] == 2
            assert c.prefetch("layers.2") is True
            with c.use("head") as w:                                                   # a wrong hint costs time only: the result is right
                assert same(w["head.norm"], t["head.norm"])
            assert status(endpoint)["owners"][0]["pool"]["prefetch_cancelled"] >= 1
            c.prefetch("layers.3"); c.cancel_prefetch("layers.3"); c.cancel_prefetch("layers.3")      # cancel during the transfer; idempotent
            time.sleep(0.4)
            pool = status(endpoint)["owners"][0]["pool"]
            assert pool["cancelled_fills"] >= 1 and all(s["state"] == "FREE" for s in pool["slots"])
    with start(endpoint, sharded(["cpu:0", "cpu:1"], variant, slots=2), fill_delay=0.1):
        with Client.connect(endpoint, device="cpu:0") as a, Client.connect(endpoint, device="cpu:0") as b:
            with a.use("emb"):
                assert a.prefetch("layers.1") is False                                 # one slot left and another session attached: kept for demand
            assert a.prefetch("layers.1") is True
            with b.use_many(["emb", "head"]) as w:                                     # demand takes back the slot that only prefetch held
                assert same(w["head"]["head.norm"], t["head.norm"])


def test_duplicate_and_stale_requests(endpoint, variant):
    with start(endpoint, sharded(["cpu:0", "cpu:1"], variant, slots=2)):
        with Client.connect(endpoint, device="cpu:0") as c:
            ch = c.channel
            r1 = ch.ask("acquire", units=["emb"], wait=None)
            ch._req -= 1
            r2 = ch.ask("acquire", units=["emb"], wait=None)                           # the same request id again: the same answer, no second lease
            assert r1["leases"] == r2["leases"] and status(endpoint)["owners"][0]["pool"]["leases"] == 1
            lease = r1["leases"][0]["lease"]
            ch.ask("release", leases=[lease]); ch.ask("release", leases=[lease])       # duplicate release
            with pytest.raises(StaleGeneration):
                ch.ask("release", leases=["0" * 32])
            with pytest.raises(ProtocolError):
                ch.ask("acquire", units=["no-such-unit"], wait=None)
            ch.cohort = "another-incarnation"
            with pytest.raises(IdentityMismatch):
                ch.ask("prefetch", unit="emb")
            ch.cohort = c.cohort["cohort"]


HOLD = """
import sys, time, torch
from paramplane import Client
c = Client.connect(sys.argv[1], device="cpu:0")
ctx = c.use("layers.0"); w = ctx.__enter__()
print("holding", flush=True)
time.sleep(60)
"""


def test_dead_client_frees_its_slot_and_live_clients_are_not_reclaimed(endpoint, variant):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    with start(endpoint, sharded(["cpu:0", "cpu:1"], variant, slots=2)):
        p = subprocess.Popen([sys.executable, "-c", HOLD, endpoint], stdout=subprocess.PIPE, text=True, env=env)
        assert p.stdout.readline().strip() == "holding"
        assert status(endpoint)["owners"][0]["pool"]["leases"] == 1
        p.kill(); p.wait()
        deadline = time.time() + 10
        while time.time() < deadline and status(endpoint)["owners"][0]["pool"]["leases"]:
            time.sleep(0.1)
        st = status(endpoint)["owners"][0]
        assert st["pool"]["leases"] == 0 and st["quarantined_slots"] == 0 and all(s["state"] == "FREE" for s in st["pool"]["slots"])   # the process is verified gone
        c = Client.connect(endpoint, device="cpu:0")
        ctx = c.use("emb"); ctx.__enter__()
        c.channel.conn.close()                                                         # the connection drops but this process lives on
        deadline = time.time() + 10
        while time.time() < deadline and not status(endpoint)["owners"][0]["quarantined_slots"]:
            time.sleep(0.1)
        st = status(endpoint)["owners"][0]
        assert st["quarantined_slots"] == 1 and sum(s["state"] == "QUARANTINED" for s in st["pool"]["slots"]) == 1    # never reused on a guess


def test_owner_loss_and_stop(endpoint, variant):
    svc = start(endpoint, sharded(["cpu:0", "cpu:1"], variant, slots=2))
    c = Client.connect(endpoint, device="cpu:0")
    assert stop(endpoint, drain_timeout=0.5) is False and svc.alive()                  # a session is attached: nothing is stopped
    with c.use("emb"):
        pass
    svc.procs[1].kill(); svc.procs[1].join()                                           # an owner dies
    assert not svc.alive()
    svc.stop(force=True)
    with pytest.raises(OwnerLost):
        with c.use("head"):
            pass
    with pytest.raises(OwnerLost):
        Client.connect(endpoint, device="cpu:0")
    assert not os.path.exists(endpoint + ".json")


def test_startup_is_transactional(endpoint):
    svc = Service.from_checkpoint(mixed_tensors(), Placement.sharded_stream(["cpu:0", "cpu:1"], slots=2), units=UNITS)
    svc.plan.devices[1].device = "nonsense-device"                                     # the second owner cannot start
    with pytest.raises(BackendUnavailable):
        svc.start(endpoint)
    assert not os.path.exists(endpoint + ".json") and not svc.procs                    # nothing published, nothing left running
    with pytest.raises(OwnerLost):
        Client.connect(endpoint, device="cpu:0")
    with pytest.raises(ParamPlaneError):
        Service.from_checkpoint(mixed_tensors(), Placement.private_reference("cpu"))   # not a service mode


def test_private_reference():
    t = mixed_tensors()
    w, man = private_reference(t, device="cpu")
    assert all(same(w[n], t[n]) for n in t) and w["emb.weight"] is w["head.weight"] and w["layers.0.w"].data_ptr() != t["layers.0.w"].data_ptr()
