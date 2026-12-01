"""Event delivery (DESIGN.md §17.3, §17.4) on the host backend, through real processes and sockets: publication before completion,
readiness before use, completion before reuse, cancellation, credits, starvation, failures. The host backend runs the same protocol
on threads: a "stream" is an ordered queue with its own thread and an event is a flag other processes can observe."""
import glob
import os
import subprocess
import sys
import threading
import time

import pytest
import torch

from paramplane import Client, Placement, Service, status
from paramplane.adapters import prefix_units
from paramplane.diagnostics import view
from paramplane.errors import CapacityExceeded, OwnerLost, ProtocolError
from paramplane.service import trace

from models import MIXED_UNITS, mixed_tensors

UNITS = prefix_units(MIXED_UNITS)


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


def start(endpoint, devices=("cpu:0", "cpu:1"), slots=2, layout="param", delivery="event", **options):
    pl = Placement.sharded_stream(list(devices), slots=slots, layout=layout, delivery=delivery, **({"min_shard_bytes": 64} if layout == "param" else {}))
    return Service.from_checkpoint(mixed_tensors(), pl, units=UNITS, options=options).start(endpoint)


def owner(endpoint, rank=0):
    return status(endpoint)["owners"][rank]


def asynchronous(client):
    """Give a host client an asynchronous compute stream, as a GPU worker has: work submitted to it runs later, in order."""
    side = client.backend.stream_new(client.device)
    client.backend.current_stream = lambda device: side
    return side


@pytest.mark.parametrize("layout", ["param", "flat", "packed", "range"])
def test_publication_precedes_completion_and_readers_wait_for_readiness(endpoint, layout):
    t = mixed_tensors()
    with start(endpoint, layout=layout, fill_delay=0.4) as svc:
        with Client.connect(endpoint, device="cpu:0") as c:
            assert c.delivery == "event" and c.layout["kind"] == layout
            syncs = owner(endpoint)["device_syncs"]
            t0 = time.time()
            r = c.channel.ask("acquire", units=["layers.1"], wait=None)
            assert time.time() - t0 < 0.25                                      # the answer does not wait for the transfer
            lease = r["leases"][0]
            ev = c.backend.event_import(lease["ready"])
            assert not c.backend.event_done(ev)                                 # published with the transfer still in flight
            st = owner(endpoint)
            assert st["published_pending"] == 1 and st["pending_transfers"] == 1 and st["pool"]["slots"][lease["slot"]]["state"] == "IN_USE"
            c.backend.event_wait(ev, None)                                      # what every consuming stream does before it reads
            spec = svc.manifest.canonical("layers.1.w")
            placed = next(p for p in c._layout.slot_layout("layers.1") if p.name == "layers.1.w")
            assert same(view(c._slots[lease["slot"]], placed.slot_offset, spec), t["layers.1.w"])
            c.channel.ask("release", leases=[lease["lease"]])                   # without an event: the reader states that its work has finished
            t0 = time.time()
            with c.use("layers.2") as w:                                        # the ordinary path waits for readiness by itself
                assert time.time() - t0 > 0.3 and not c.verify_unit(w) and same(w["layers.2.w"], t["layers.2.w"])
            st = owner(endpoint)
            assert st["device_syncs"] == syncs and c.stats["device_syncs"] == 0  # nothing on the request path synchronized a device
            assert st["wait_seconds"]["count"] == 2 and st["wait_seconds"]["max"] > 0.3 and st["transfer_seconds"]["p50"] > 0.3
            assert st["transport"]["one_sided"] and not st["transport"]["collective"] and st["delivery"] == "event"
        assert c.stats["device_syncs"] == 1                                     # the final drain of close()


def test_overwrite_waits_for_the_readers_completion_event(endpoint):
    """One slot. A reader leaves its block while its (asynchronous) work on the unit is still running. The slot is logically free,
    but nothing may overwrite it before the reader's completion event has completed; a request that gives up meanwhile causes no
    transfer at all."""
    t = mixed_tensors()
    with start(endpoint, slots=1, acquire_timeout=20.0) as svc:
        a, b = Client.connect(endpoint, device="cpu:0"), Client.connect(endpoint, device="cpu:0")
        side = asynchronous(a)
        gate = threading.Event()
        with a.use("layers.0"):
            raw = a._slots[0]
            side.submit(gate.wait)                                              # this reader's device work is not finished ...
        assert len(a._done) == 1                                                # ... when it releases: the release carried a pending completion event
        placed = {p.name: p for p in svc.manifest.unit_layout("layers.0")}
        intact = lambda: all(same(view(raw, p.slot_offset, p.spec), t[n]) for n, p in placed.items())
        st = owner(endpoint)
        assert st["pool"]["slots"][0]["state"] == "FREE" and st["pool"]["slots"][0]["deps"] >= 1 and st["transfers"] == 1
        with pytest.raises(CapacityExceeded) as e:
            with b.use("layers.3", timeout=0.4):                               # reserved, but its transfer cannot start
                pass
        assert "did not start" in str(e.value) and intact()
        st = owner(endpoint)
        assert st["transfers"] == 1 and st["pool"]["cancelled_fills"] == 1 and st["pool"]["slots"][0]["state"] == "FREE"   # cancelled before any byte moved
        got, ctx = [], b.use("layers.3")
        th = threading.Thread(target=lambda: got.append(ctx.__enter__()))
        th.start()
        time.sleep(0.5)
        st = owner(endpoint)
        assert not got and intact() and st["pending_fills"] == 1 and st["transfers"] == 1          # the reader's bytes are untouched while it may still read them
        gate.set()                                                              # the reader's work completes
        th.join(timeout=10)
        assert got and same(got[0]["layers.3.w"], t["layers.3.w"]) and not b.verify_unit(got[0])
        st = owner(endpoint)
        assert st["deferred_fills"] >= 1 and st["transfers"] == 2 and st["quarantined_slots"] == 0
        ctx.__exit__(None, None, None)
        a.prefetch("emb")                                                       # any later answer carries the acknowledgement
        assert not a._done                                                      # the completion event was kept until the owner let go of it
        b.close(); a.close()


def test_rapid_generations_many_readers_and_bounded_event_state(endpoint):
    t = mixed_tensors()
    with start(endpoint, devices=("cpu:0", "cpu:1", "cpu:2"), slots=2) as svc:
        units = list(svc.manifest.units)
        errs, most = [], []

        def reader(i):
            try:
                with Client.connect(endpoint, device="cpu:1") as c:
                    order = units[i:] + units[:i]
                    for k in range(40):
                        u = order[k % len(order)]
                        with c.use(u, hint=order[(k + 1) % len(order)] if i % 2 else None) as w:
                            assert not c.verify_unit(w) and all(same(w[n], t[n]) for n in w)
                        most.append(len(c._done))
            except Exception as e:                                             # pragma: no cover
                errs.append(repr(e))

        th = [threading.Thread(target=reader, args=(i,)) for i in range(4)]
        [x.start() for x in th]; [x.join() for x in th]
        assert not errs, errs
        st = status(endpoint, verify=True, full=True)["owners"]
        o = st[1]
        assert all(x["verify"]["intact"] for x in st) and o["pool"]["leases"] == 0 and o["quarantined_slots"] == 0
        assert max(s["generation"] for s in o["pool"]["slots"]) > 10 and all(s["state"] == "FREE" for s in o["pool"]["slots"])   # the same allocations, many generations
        assert max(most) <= 4                                                   # completion events are acknowledged and destroyed, not accumulated
        assert o["bytes_from"][0] > 0 and o["bytes_from"][2] > 0 and st[0]["transfers"] == 0 and st[2]["sessions_total"] == 0     # idle owners only supplied bytes
        assert len(o["session_stats"]) == 4 and all(v["acquires"] == 40 for v in o["session_stats"].values())                   # every worker progressed
        assert o["pool"]["coalesced"] > 0 and o["wait_seconds"]["count"] == 160
    assert not glob.glob(f"/dev/shm/paramplane-{os.getpid()}-ev-*")           # this process's events were all destroyed
    assert svc.exitcodes == [0, 0, 0]                                           # every owner process ended normally


def test_cancellation_during_transfer_keeps_the_destination(endpoint):
    t = mixed_tensors()
    with start(endpoint, slots=1, fill_delay=0.3):
        with Client.connect(endpoint, device="cpu:0") as c:
            assert c.prefetch("layers.3") is True
            time.sleep(0.1)                                                     # its transfer is in flight
            c.cancel_prefetch("layers.3")
            st = owner(endpoint)
            assert st["pool"]["slots"][0]["state"] == "FREE" and st["pool"]["slots"][0]["deps"] == 1 and st["pending_transfers"] == 1
            assert c.prefetch("layers.1") is False                              # speculation never queues behind unfinished work on a slot
            t0 = time.time()
            with c.use("head") as w:                                            # demand may: its transfer is ordered after the cancelled one
                assert same(w["head.norm"], t["head.norm"]) and not c.verify_unit(w)
            assert time.time() - t0 > 0.4                                       # the rest of the cancelled transfer, then its own
            time.sleep(0.05)
            st = owner(endpoint)
            assert st["pool"]["cancelled_fills"] == 1 and st["transfers"] == 2 and st["pool"]["prefetch_cancelled"] == 1


def test_credits_and_synchronous_owner_refuses_events(endpoint):
    with start(endpoint, slots=2, credits_per_session=1):
        with Client.connect(endpoint, device="cpu:0") as a, Client.connect(endpoint, device="cpu:0") as b:
            with pytest.raises(CapacityExceeded) as e:
                with a.use_many(["emb", "head"]):
                    pass
            assert "credits" in str(e.value)
            with a.use("emb"), b.use("head"):                                   # one unit each: both progress
                with pytest.raises(CapacityExceeded):
                    with a.use("layers.0", timeout=0.2):
                        pass
            assert owner(endpoint)["credit_refusals"] == 2
    with start(endpoint, delivery="sync"):
        with Client.connect(endpoint, device="cpu:0") as c:
            assert c.delivery == "sync" and not c.events
            r = c.channel.ask("acquire", units=["emb"], wait=None)
            assert "ready" not in r["leases"][0]
            ev = c.backend.event_new()
            c.backend.event_record(ev)
            with pytest.raises(ProtocolError):
                c.channel.ask("release", leases=[r["leases"][0]["lease"]], done={"id": "x", "handle": c.backend.event_export(ev)})
            c.backend.event_free(ev)
            c.channel.ask("release", leases=[r["leases"][0]["lease"]])
            with c.use("head"):
                pass
            assert c.stats["device_syncs"] == 1                                 # the synchronous path synchronizes at every lease boundary


def test_a_busy_unit_cannot_starve_a_waiting_request(endpoint):
    """One slot. Two workers re-request the same unit without pause, so its generation always has a reader. A third worker's
    request for another unit must still be served: after `starvation_wait` newer requests stop joining the live generation."""
    t = mixed_tensors()
    with start(endpoint, slots=1, starvation_wait=0.2, acquire_timeout=30.0):
        stop = threading.Event()
        errs, counts = [], [0, 0]

        def busy(i):
            try:
                with Client.connect(endpoint, device="cpu:0") as c:
                    time.sleep(0.05 * i)
                    while not stop.is_set():
                        with c.use("emb"):
                            time.sleep(0.1)
                        counts[i] += 1
            except Exception as e:                                             # pragma: no cover
                errs.append(repr(e))

        th = [threading.Thread(target=busy, args=(i,)) for i in range(2)]
        [x.start() for x in th]
        time.sleep(0.5)
        with Client.connect(endpoint, device="cpu:0") as c:
            t0 = time.time()
            with c.use("head", timeout=20.0) as w:
                waited = time.time() - t0
                assert same(w["head.norm"], t["head.norm"])
        before = list(counts)
        time.sleep(0.6)
        stop.set()
        [x.join() for x in th]
        st = owner(endpoint)
        assert not errs and waited < 5.0 and st["starvation_holds"] >= 1          # served long before the acquire timeout
        assert counts[0] > before[0] and counts[1] > before[1]                    # and the busy workers went on afterwards


def test_disconnected_reader_with_unfinished_work_quarantines_the_slot(endpoint):
    with start(endpoint, slots=2):
        a = Client.connect(endpoint, device="cpu:0")
        side = asynchronous(a)
        gate = threading.Event()
        with a.use("layers.0"):
            side.submit(gate.wait)
        a.channel.conn.close()                                                  # the connection drops; the process lives and its work is unfinished
        deadline = time.time() + 10
        while time.time() < deadline and not owner(endpoint)["quarantined_slots"]:
            time.sleep(0.1)
        st = owner(endpoint)
        assert st["quarantined_slots"] == 1 and sum(s["state"] == "QUARANTINED" for s in st["pool"]["slots"]) == 1     # never overwritten on a guess
        with Client.connect(endpoint, device="cpu:0") as b:                     # the other slot still serves
            for u in ("emb", "head", "layers.2"):
                with b.use(u) as w:
                    assert not b.verify_unit(w)
        gate.set()


GONE = """
import sys, time, threading
from paramplane import Client
c = Client.connect(sys.argv[1], device="cpu:0")
side = c.backend.stream_new(c.device)
c.backend.current_stream = lambda device: side
with c.use("layers.0"):
    side.submit(lambda: time.sleep(600))
print("released", flush=True)
time.sleep(600)
"""


def test_dead_reader_with_unfinished_work_does_not_block_the_slot(endpoint):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    with start(endpoint, slots=1):
        p = subprocess.Popen([sys.executable, "-c", GONE, endpoint], stdout=subprocess.PIPE, text=True, env=env)
        assert p.stdout.readline().strip() == "released"
        st = owner(endpoint)
        assert st["pool"]["slots"][0]["deps"] >= 1 and glob.glob(f"/dev/shm/paramplane-{p.pid}-ev-*")
        with Client.connect(endpoint, device="cpu:0") as b:
            with pytest.raises(CapacityExceeded):
                with b.use("head", timeout=0.3):                                # while the reader lives, its unfinished work protects the slot
                    pass
            p.kill(); p.wait()
            with b.use("head", timeout=10.0) as w:                              # the process is verified gone: its events no longer bind anything
                assert not b.verify_unit(w)
        st = owner(endpoint)
        assert st["quarantined_slots"] == 0 and not glob.glob(f"/dev/shm/paramplane-{p.pid}-ev-*")


def test_owner_lost_during_a_transfer_is_an_error_not_a_hang(endpoint):
    svc = start(endpoint, fill_delay=60.0)
    c = Client.connect(endpoint, device="cpu:0")
    out = []

    def use():
        try:
            with c.use("emb"):
                out.append("entered")
        except OwnerLost as e:
            out.append(e)

    th = threading.Thread(target=use)
    th.start()
    time.sleep(0.5)
    assert not out                                                              # waiting for readiness
    svc.procs[0].kill(); svc.procs[0].join()
    th.join(timeout=15)
    assert out and isinstance(out[0], OwnerLost)
    svc.stop(force=True)
    c.close()


def test_hints_and_traces(endpoint):
    with start(endpoint, slots=2, fill_delay=0.05, trace=True) as svc:
        units = list(svc.manifest.units)
        with Client.connect(endpoint, device="cpu:0", trace=True) as c:
            side = asynchronous(c)
            for i, u in enumerate(units):
                with c.use(u, hint=units[i + 1] if i + 1 < len(units) else None) as w:
                    side.submit(lambda: time.sleep(0.08))                       # the unit's (asynchronous) computation
            side.drain()
            time.sleep(0.1)
            mine = c.trace_events()
            assert c.stats["prefetch_sent"] == len(units) - 1
        theirs = trace(endpoint)
        tr = [e for e in theirs if e["kind"] == "transfer" and e["owner"] == 0]
        comp = [e for e in mine if e["kind"] == "compute"]
        assert len(tr) == len(units) and len(comp) == len(units) and all(e["end"] >= e["start"] for e in tr) and all(e["end"] >= e["released"] for e in comp)
        assert sum(1 for e in mine if e["kind"] == "acquire") == len(units)
        # the transfer of the hinted unit ran while the previous unit was being computed
        overlap = sum(1 for k in range(1, len(units)) for x in tr if x["unit"] == units[k] and x["start"] < comp[k - 1]["end"])
        assert overlap >= len(units) - 2 and owner(endpoint)["pool"]["prefetch_used"] >= len(units) - 2
        assert trace(endpoint) == []                                            # reading a trace clears it
