"""Event delivery on a GPU (opt in: pytest --cuda). One GPU is enough: two owners share the device (allow_shared_device), so the
interprocess events, the transfer streams and the completion protocol are the real ones; only the copies are not cross-device
(tests/cuda/test_multi_gpu.py covers those). `stall_ops` makes a transfer slow on the device so that publication, readiness and
completion can be told apart."""
import os
import subprocess
import sys
import time

import pytest
import torch

from paramplane import Client, Placement, Service, status
from paramplane.adapters import module, prefix_units
from paramplane.errors import CapacityExceeded

from models import TIES, UNITS, TinyLM, big_tensors, stall, tiny_lm

pytestmark = pytest.mark.cuda
DEV = "cuda:0"
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src")


def start(endpoint, slots=2, layout="param", delivery="event", tensors=None, **options):
    pl = Placement.sharded_stream([DEV, DEV], slots=slots, allow_shared_device=True, layout=layout, delivery=delivery)
    return Service.from_checkpoint(tensors if tensors is not None else big_tensors(), pl, units=prefix_units(["layers.*"]), options=options).start(endpoint)


def owner(endpoint, rank=0):
    return status(endpoint)["owners"][rank]


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.cpu(), b.cpu())


@pytest.mark.parametrize("layout", ["param", "flat", "packed", "range"])
def test_stalled_transfer_is_published_first_and_read_after_it_completes(endpoint, layout):
    t = big_tensors()
    with start(endpoint, layout=layout, stall_ops=60) as svc:
        assert svc.plan.layout["kind"] == layout and (layout == "flat" or svc.plan.layout["split_tensors"] >= 6)
        assert layout != "packed" or svc.plan.layout["max_copies_per_unit"] == 3                   # two owners: two transfers and one copy-out per unit
        with Client.connect(endpoint, device=DEV) as c:
            with c.use("layers.0") as w:                                        # the first use pays for library start-up in the owner: not judged
                w["layers.0.w"].sum().item()
            syncs = owner(endpoint)["device_syncs"]
            pending = c.stats["ready_pending"]
            got = {}
            t0 = time.time()
            for u in ("layers.3", "layers.1", "layers.4"):
                with c.use(u) as w:                                             # returns while the transfer is stalled on the device ...
                    got[u] = (w[u + ".w"].clone(), w[u + ".b"].clone())         # ... and this work is ordered after it on the device
            host = time.time() - t0
            assert c.stats["device_syncs"] == 0 and c.stats["ready_pending"] - pending >= 2          # bound before the bytes were there
            st = owner(endpoint)
            assert st["published_pending"] >= 2 and st["device_syncs"] == syncs                      # no device-wide synchronization on the request path
            torch.cuda.synchronize()
            total = time.time() - t0
            for u, (w_, b_) in got.items():
                assert same(w_, t[u + ".w"]) and same(b_, t[u + ".b"]), u       # exact bytes although nothing waited on the host
            assert host < total                                                 # the host ran ahead of the device
            st = owner(endpoint)
            assert st["wait_seconds"]["count"] >= 4 and st["transfer_seconds"]["max"] > 0.05 and st["peer_bytes"] > 0 and all(b > 0 for b in st["bytes_from"])
        assert status(endpoint, verify=True, full=True)["owners"][0]["verify"]["intact"]


@pytest.mark.parametrize("layout", ["param", "packed", "range"])
def test_slot_is_not_overwritten_under_a_delayed_reader_on_another_stream(endpoint, layout):
    """One slot. The reader's work on a unit runs on a side stream behind a long computation; the block is left at once and the next
    unit is requested immediately. The overwrite must follow the side stream's read."""
    t = big_tensors()
    with start(endpoint, slots=1, layout=layout):
        with Client.connect(endpoint, device=DEV) as c:
            side = torch.cuda.Stream()
            got = []
            for u in ("layers.0", "layers.1", "layers.2"):
                with c.use(u, streams=[side]) as w:
                    keep = stall(side, 40)                                      # slow work on the side stream ...
                    with torch.cuda.stream(side):
                        got.append((u, w[u + ".w"].clone()))                    # ... then the read of the weights
            assert c.stats["device_syncs"] == 0
            with c.use("layers.5") as w:
                last = w["layers.5.w"].clone()
            torch.cuda.synchronize()
            for u, v in got:
                assert same(v, t[u + ".w"]), u                                  # each read saw its own generation, not the next one
            assert same(last, t["layers.5.w"])
            st = owner(endpoint)
            assert st["deferred_fills"] >= 2 and st["pool"]["slots"][0]["generation"] == 4 and st["quarantined_slots"] == 0


def test_many_generations_without_any_host_wait(endpoint):
    t = big_tensors()
    with start(endpoint, slots=2) as svc:
        units = list(svc.manifest.units)
        with Client.connect(endpoint, device=DEV) as c:
            acc = torch.zeros(768, device=DEV)
            ref = torch.zeros(768)
            most = 0
            for k in range(150):
                u = units[(k * 5) % len(units)]
                with c.use(u, hint=units[((k + 1) * 5) % len(units)]) as w:
                    acc = acc + w[u + ".w"][k % 768].float() + w[u + ".b"]       # enqueued; the block is left before it ran
                ref = ref + t[u + ".w"][k % 768].float() + t[u + ".b"]
                most = max(most, len(c._done))
            assert c.stats["device_syncs"] == 0 and most <= 6                   # completion events are acknowledged and destroyed as the run proceeds
            assert torch.allclose(acc.cpu(), ref, rtol=1e-5, atol=1e-4)
            st = owner(endpoint)
            assert st["pool"]["leases"] == 0 and st["quarantined_slots"] == 0 and sum(s["generation"] for s in st["pool"]["slots"]) >= 100
            assert st["pool"]["prefetch_used"] > 0
    assert svc.exitcodes == [0, 0]                                              # the owners ended normally (no thread was left inside the CUDA runtime)


def test_model_outputs_are_identical_in_every_layout_and_delivery(endpoint):
    ref = tiny_lm().cuda()
    ids = torch.randint(0, 37, (2, 11), generator=torch.Generator().manual_seed(3)).cuda()
    want = ref(ids).cpu()
    outs = {}
    for layout, delivery in (("param", "event"), ("flat", "event"), ("param", "sync"), ("flat", "sync"), ("packed", "event"), ("packed", "sync"), ("range", "event"), ("range", "sync")):
        pl = Placement.sharded_stream([DEV, DEV], slots=2, allow_shared_device=True, layout=layout, delivery=delivery, **({"min_shard_bytes": 64} if layout == "param" else {}))
        with Service.from_checkpoint(ref.state_dict(), pl, units=prefix_units(UNITS), ties=TIES).start(endpoint) as svc:
            assert layout == "flat" or svc.plan.layout["split_tensors"] > 0
            for depth in (0, 1):
                with Client.connect(endpoint, device=DEV) as c:
                    m = c.wrap(module(lambda: TinyLM()), prefetch_depth=depth)
                    outs[(layout, delivery, depth)] = torch.stack([m(ids) for _ in range(3)]).cpu()
                    assert (c.stats["device_syncs"] == 0) == (delivery == "event")
    for k, v in outs.items():
        assert torch.equal(v, want.expand_as(v)), k                             # one process: bit for bit, however the weights arrive


READER = """
import sys, time, torch
sys.path.insert(0, sys.argv[2])
from paramplane import Client
c = Client.connect(sys.argv[1], device="cuda:0", on_owner_loss=sys.argv[4])
if sys.argv[3] == "hold-work":                  # leave the block with a long computation on the unit still running
    with c.use("layers.0") as w:
        a = torch.randn(3072, 3072, device="cuda")
        for _ in range(4000):
            a = (a @ a).clamp_(-1.0, 1.0)
        x = w["layers.0.w"].clone()
    print("released", flush=True)
    time.sleep(600)
else:                                           # read a unit whose transfer is stalled in the owner
    with c.use("layers.0") as w:
        print("entered", flush=True)
        x = w["layers.0.w"].float().sum().item()
    print("read", flush=True)
"""


def spawn(endpoint, mode, on_loss="warn"):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    return subprocess.Popen([sys.executable, "-c", READER, endpoint, SRC, mode, on_loss], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)


def test_killed_reader_with_unfinished_work_does_not_stall_the_owner(endpoint):
    """A reader released a lease with its device work still running and is then killed. The owner must not have made any of its
    streams wait on that reader's event (such a wait would never end): the slot is served again once the process is gone."""
    t = big_tensors()
    with start(endpoint, slots=1):
        p = spawn(endpoint, "hold-work")
        assert p.stdout.readline().strip() == "released"
        with Client.connect(endpoint, device=DEV) as b:
            with pytest.raises(CapacityExceeded):
                with b.use("layers.2", timeout=0.5):                           # the reader's work is unfinished: its slot is protected
                    pass
            assert owner(endpoint)["pool"]["slots"][0]["deps"] >= 1
            p.kill(); p.wait()
            t0 = time.time()
            with b.use("layers.2", timeout=30.0) as w:
                got = w["layers.2.w"].clone()
            torch.cuda.synchronize()
            assert same(got, t["layers.2.w"]) and time.time() - t0 < 20.0
            for u in ("layers.4", "layers.1"):                                  # and the slot keeps working
                with b.use(u) as w:
                    assert not b.verify_unit(w)
        st = owner(endpoint)
        assert st["quarantined_slots"] == 0 and st["pool"]["leases"] == 0


def test_owner_lost_with_a_transfer_in_flight_ends_the_reader_visibly(endpoint):
    """The owner dies while a transfer it announced is unfinished. The reader's stream would wait forever; the watchdog reports the
    loss and (on_owner_loss="exit") ends the process instead of leaving it hung."""
    svc = start(endpoint, slots=2, stall_ops=6000)
    try:
        p = spawn(endpoint, "read-stalled", "exit")
        assert p.stdout.readline().strip() == "entered"
        time.sleep(0.5)
        assert p.poll() is None                                                 # waiting on the device for a transfer that is stalled
        for proc in svc.procs:
            proc.kill()
        code = p.wait(timeout=30)
        err = p.stderr.read()
        assert code == 71 and "owner process" in err and "is gone" in err, (code, err[-400:])
    finally:
        svc.stop(force=True)
