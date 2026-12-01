import pytest

from paramplane.errors import ProtocolError, StaleGeneration
from paramplane.lifecycle import Dep, Pool, State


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


# ---- event delivery: what a slot's next overwrite must follow (DESIGN.md §17.3)
def test_dependencies_of_a_slot_follow_it_across_generations():
    p = Pool(1)
    s = p.slots[0]
    g1 = fill(p, s, "a"); p.add_waiter(s, "r")
    p.finish_fill(s, g1, ready="ready-1", ready_handle="h1")                  # published with its ready event
    assert s.state == State.READY and s.ready == "ready-1" and [d.event for d in s.deps] == ["ready-1"]
    p.attach(s, "L1", "A", "r"); p.add_waiter(s, "r2"); p.attach(s, "L2", "B", "r2")
    done = Dep("done-A", "A", ("rid",), "hA")
    assert p.release("L1", "A", done) is True
    assert s.state == State.IN_USE and done in s.deps                         # still read by B; A's completion is already recorded
    assert p.release("L1", "A", done) is False and s.deps.count(done) == 1    # a repeated release adds nothing
    p.release("L2", "B", Dep("done-B", "B", ("rid2",), "hB"))
    assert s.state == State.FREE and s.ready is None                          # logically free ...
    assert [d.event for d in s.deps] == ["ready-1", "done-A", "done-B"]       # ... and the next overwrite follows the transfer and both readers
    p.reserve(s, "b"); p.begin_fill(s)
    deps = p.take_deps(s)
    assert [d.event for d in deps] == ["ready-1", "done-A", "done-B"] and s.deps == []      # handed to the fill exactly once
    p.finish_fill(s, s.generation, ready="ready-2")
    assert [d.event for d in s.deps] == ["ready-2"] and [d.generation for d in s.deps] == [2]


def test_a_cancelled_transfer_still_binds_the_slot_and_a_stale_completion_does_not():
    p = Pool(1)
    s = p.slots[0]
    g1 = fill(p, s, "a"); p.add_ticket(s, "T", "A")
    p.finish_fill(s, g1, ready="ready-1")                                     # submitted for a prefetch
    p.drop_ticket("T")                                                        # cancelled while in flight
    assert s.state == State.FREE and [d.event for d in s.deps] == ["ready-1"] # free to reserve, but the transfer still owns the memory
    p.leases["ghost"] = (0, g1, "A")                                          # a lease that outlives its generation
    g2 = fill(p, s, "b")
    assert [d.event for d in p.take_deps(s)] == ["ready-1"]
    p.finish_fill(s, g2, ready="ready-2")
    p.release("ghost", "A", Dep("late", "A", ("x",)))                         # refers to generation 1: generation 2 does not depend on it
    assert [d.event for d in s.deps] == ["ready-2"]


def test_quarantined_slot_is_never_handed_out():
    p = Pool(2)
    s = p.slots[0]
    g = fill(p, s, "a"); p.add_waiter(s, "r"); p.finish_fill(s, g, ready="e"); p.attach(s, "L", "A", "r"); p.add_ticket(s, "T", "B")
    p.quarantine_slot(s)
    assert s.state == State.QUARANTINED and not p.leases and not p.tickets and p.live("a") is None and p.free() == [p.slots[1]]
    with pytest.raises(ProtocolError):
        p.reserve(s, "b")
