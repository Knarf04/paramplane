import pytest

from paramplane.errors import ProtocolError, StaleGeneration
from paramplane.lifecycle import Pool, State


def fill(pool, slot, unit):
    pool.reserve(slot, unit)
    gen = pool.begin_fill(slot)
    return gen


def test_one_generation_many_readers():
    p = Pool(2)
    s = p.slots[0]
    gen = fill(p, s, "u")
    assert p.live("u") is s and s.state == State.FILLING
    p.add_waiter(s, "r1"); p.add_waiter(s, "r2")
    p.finish_fill(s, gen)
    assert s.state == State.READY
    p.attach(s, "L1", "sessA", "r1"); p.attach(s, "L2", "sessB", "r2")
    assert s.state == State.IN_USE and len(s.readers) == 2
    assert p.release("L1", "sessA") is True
    assert s.state == State.IN_USE and p.live("u") is s                    # still read by the other session
    assert p.release("L2", "sessB") is True
    assert s.state == State.FREE and s.unit is None and p.live("u") is None   # freed at once; old contents are not served
    assert p.release("L2", "sessB") is False                               # a repeated release is harmless
    with pytest.raises(StaleGeneration):
        p.release("never", "sessA")


def test_generation_changes_on_reuse_and_stale_release_is_inert():
    p = Pool(1)
    s = p.slots[0]
    g1 = fill(p, s, "a"); p.add_waiter(s, "r"); p.finish_fill(s, g1); p.attach(s, "L", "sess", "r")
    p.leases["ghost"] = (0, g1, "sess")                                    # a lease that outlives its generation
    p.release("L", "sess")
    g2 = fill(p, s, "b"); p.add_waiter(s, "r2"); p.finish_fill(s, g2); p.attach(s, "M", "sess", "r2")
    assert g2 == g1 + 1
    p.release("ghost", "sess")                                             # refers to generation g1: must not touch generation g2
    assert s.state == State.IN_USE and s.unit == "b" and s.readers == {"M"}


def test_cancelled_prefetch_finishes_its_transfer_first():
    p = Pool(2)
    s = p.slots[0]
    gen = fill(p, s, "u")
    p.add_ticket(s, "T", "sess")
    p.drop_ticket("T")                                                     # cancelled while the transfer is in flight
    assert s.state == State.FILLING and p.free() == [p.slots[1]]           # the transfer still owns its destination
    p.finish_fill(s, gen)
    assert s.state == State.FREE and p.stats["cancelled_fills"] == 1
    p.drop_ticket("T")                                                     # idempotent


def test_ticket_becomes_demand_without_a_gap():
    p = Pool(1)
    s = p.slots[0]
    gen = fill(p, s, "u"); p.add_ticket(s, "T", "sess"); p.finish_fill(s, gen)
    assert s.state == State.READY and p.speculative() == [s]
    p.add_waiter(s, "r")                                                   # demand first, then the ticket ends
    p.drop_ticket("T", used=True)
    assert s.state == State.READY and p.speculative() == []
    p.attach(s, "L", "sess", "r")
    assert s.state == State.IN_USE and p.stats["prefetch_used"] == 1


def test_failed_fill_reaches_waiters_and_is_retired():
    p = Pool(1)
    s = p.slots[0]
    gen = fill(p, s, "u"); p.add_waiter(s, "r")
    p.finish_fill(s, gen, error="boom")
    assert s.failed == "boom" and p.live("u") is None
    with pytest.raises(ProtocolError):
        p.attach(s, "L", "sess", "r")
    p.drop_waiter(s, "r")
    assert s.state == State.FREE


def test_quarantine_and_session_end():
    p = Pool(2)
    a, b = p.slots
    for s, u, lease, sess in ((a, "x", "L1", "dead"), (b, "y", "L2", "clean")):
        g = fill(p, s, u); p.add_waiter(s, "r"); p.finish_fill(s, g); p.attach(s, lease, sess, "r")
    assert p.quarantine_session("dead") == [0]
    assert a.state == State.QUARANTINED and p.free() == []                 # never reused
    p.end_session("clean")
    assert b.state == State.FREE


def test_illegal_transitions():
    p = Pool(1)
    s = p.slots[0]
    with pytest.raises(ProtocolError):
        p.begin_fill(s)
    gen = fill(p, s, "u")
    with pytest.raises(ProtocolError):
        p.reserve(s, "v")
    with pytest.raises(ProtocolError):
        p.attach(s, "L", "sess")                                           # not readable before the transfer completed
    with pytest.raises(ProtocolError):
        p.finish_fill(s, gen + 1)
