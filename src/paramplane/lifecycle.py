"""Slot lifecycle of a streaming owner (DESIGN.md §8). Pure state, no I/O, no CUDA: the owner drives it under one lock.

    FREE -> RESERVED -> FILLING -> READY -> IN_USE -> RETIRING -> FREE
                                     \\-> no interest left -> RETIRING

A slot is a reusable allocation. A *generation* is one materialization of one unit in it. Interest in a generation is
  readers   leases held by sessions (permission to read the bytes),
  waiters   demand requests waiting for the fill to finish,
  tickets   prefetch reservations (no permission to read).
A generation is retired when it is READY or IN_USE with no interest left; a fill that loses all interest finishes first and is then
retired (the transfer still owns its destination until it completes). A slot whose readers cannot be proven finished is QUARANTINED
and never reused. Reusing a slot's memory is not a cache: a FREE slot's old contents are never served.

Completion (DESIGN.md §17.3). With synchronous delivery a release states that the reader's device work has finished and a published
fill has finished, so FREE means "may be overwritten now". With event delivery neither is true at the time of the message: a fill
is published with a ready event that may still be pending, and a release carries a completion event that may still be pending.
A slot therefore keeps `deps`: every event that must complete before its memory is written again (its last fill's ready event and
its readers' completion events). FREE then means "the next overwrite may be enqueued behind `deps`"; the owner passes them to the
transport and nothing waits on the host. Events are opaque here.
"""
from __future__ import annotations

from enum import Enum

from .errors import ProtocolError, StaleGeneration


class State(str, Enum):
    FREE = "FREE"
    RESERVED = "RESERVED"
    FILLING = "FILLING"
    READY = "READY"
    IN_USE = "IN_USE"
    RETIRING = "RETIRING"
    QUARANTINED = "QUARANTINED"


LIVE = (State.RESERVED, State.FILLING, State.READY, State.IN_USE)


class Dep:
    """An event the next overwrite of a slot must be ordered after. session/leases: whose completion it is (None: the owner's own
    ready event); handle: what the session exported (to clean up after a session that ended without doing so)."""

    __slots__ = ("event", "session", "leases", "handle", "generation", "acked")

    def __init__(self, event, session: str | None = None, leases: tuple = (), handle=None, generation: int = 0):
        self.event, self.session, self.leases, self.handle, self.generation = event, session, tuple(leases), handle, generation
        self.acked = False


class Slot:
    def __init__(self, index: int):
        self.index = index
        self.state = State.FREE
        self.unit: str | None = None
        self.generation = 0
        self.readers: set[str] = set()
        self.waiters: set[str] = set()
        self.tickets: set[str] = set()
        self.failed: str | None = None
        self.ready = None                        # event delivery: the ready event of the current generation (None: synchronous)
        self.ready_handle = None
        self.deps: list[Dep] = []                # events the next overwrite must follow

    def interest(self) -> int:
        return len(self.readers) + len(self.waiters) + len(self.tickets)

    def describe(self) -> dict:
        return {"slot": self.index, "state": self.state.value, "unit": self.unit, "generation": self.generation,
                "readers": len(self.readers), "waiters": len(self.waiters), "tickets": len(self.tickets), "deps": len(self.deps)}


class Pool:
    """Slots of one owner and the leases and tickets that refer to them."""

    def __init__(self, n_slots: int):
        self.slots = [Slot(i) for i in range(n_slots)]
        self.leases: dict[str, tuple[int, int, str]] = {}            # lease id -> (slot, generation, session)
        self.tickets: dict[str, tuple[int, int, str]] = {}           # ticket id -> (slot, generation, session)
        self.released: dict[str, None] = {}                          # recently released lease ids (release is idempotent)
        self.stats = {"fills": 0, "coalesced": 0, "retired": 0, "cancelled_fills": 0, "prefetch_dropped": 0, "prefetch_used": 0, "prefetch_cancelled": 0}

    # ---- lookup
    def live(self, unit: str) -> Slot | None:
        for s in self.slots:
            if s.unit == unit and s.state in LIVE and s.failed is None:
                return s
        return None

    def free(self) -> list[Slot]:
        return [s for s in self.slots if s.state == State.FREE]

    def speculative(self) -> list[Slot]:
        """Live generations held only by prefetch tickets: demand may take them back."""
        return [s for s in self.slots if s.state in LIVE and not s.readers and not s.waiters]

    # ---- transitions
    def reserve(self, slot: Slot, unit: str) -> None:
        if slot.state != State.FREE:
            raise ProtocolError(f"slot {slot.index} is {slot.state.value}, not FREE")
        slot.state, slot.unit, slot.failed = State.RESERVED, unit, None
        slot.generation += 1

    def begin_fill(self, slot: Slot) -> int:
        if slot.state != State.RESERVED:
            raise ProtocolError(f"slot {slot.index} is {slot.state.value}, not RESERVED")
        slot.state = State.FILLING
        self.stats["fills"] += 1
        return slot.generation

    def finish_fill(self, slot: Slot, generation: int, error: str | None = None, ready=None, ready_handle=None) -> None:
        """Synchronous delivery: the transfer into the slot completed (its bytes are final on the device), or failed.
        Event delivery: the transfer was submitted and its ready event recorded (`ready`); the generation may be published, and
        every consumer must order its reads after that event. The event also joins the slot's dependencies: whatever writes the
        slot next must follow this transfer, also when it was cancelled."""
        if slot.state != State.FILLING or slot.generation != generation:
            raise ProtocolError(f"slot {slot.index}: fill of generation {generation} finished in state {slot.state.value} / generation {slot.generation}")
        if error is not None:
            slot.failed = error
        slot.ready, slot.ready_handle = ready, ready_handle
        if ready is not None:
            slot.deps.append(Dep(ready, None, (), None, generation))
        slot.state = State.READY
        if slot.failed is None and not slot.interest():
            self.stats["cancelled_fills"] += 1
        self._settle(slot)

    def add_waiter(self, slot: Slot, request: str) -> None:
        slot.waiters.add(request)

    def drop_waiter(self, slot: Slot, request: str) -> None:
        slot.waiters.discard(request)
        self._settle(slot)

    def attach(self, slot: Slot, lease: str, session: str, request: str | None = None) -> None:
        """A session becomes a reader of a READY generation."""
        if slot.state not in (State.READY, State.IN_USE) or slot.failed is not None:
            raise ProtocolError(f"slot {slot.index} is not readable ({slot.state.value}, {slot.failed})")
        if request is not None:
            slot.waiters.discard(request)
        slot.readers.add(lease)
        slot.state = State.IN_USE
        self.leases[lease] = (slot.index, slot.generation, session)

    def take_deps(self, slot: Slot) -> list[Dep]:
        """The events the fill that is about to be submitted must follow. The slot forgets them: the caller keeps them alive until
        they have completed."""
        deps, slot.deps = slot.deps, []
        return deps

    def release(self, lease: str, session: str, done: Dep | None = None) -> bool:
        """Synchronous delivery (done None): the session's work on the lease has completed on its device. Event delivery: the session
        recorded `done` after its last use; the slot's next overwrite is ordered after it. Idempotent: True when released now,
        False when it already was."""
        if lease not in self.leases:
            if lease in self.released:
                return False
            raise StaleGeneration(f"unknown lease {lease}")
        index, generation, owner = self.leases[lease]
        if owner != session:
            raise ProtocolError("a lease can only be released by the session that holds it")
        del self.leases[lease]
        self.released[lease] = None
        while len(self.released) > 4096:
            self.released.pop(next(iter(self.released)))
        slot = self.slots[index]
        if slot.generation == generation:
            if done is not None and not any(d is done for d in slot.deps):
                slot.deps.append(done)
            slot.readers.discard(lease)
            self._settle(slot)
        return True

    def add_ticket(self, slot: Slot, ticket: str, session: str) -> None:
        slot.tickets.add(ticket)
        self.tickets[ticket] = (slot.index, slot.generation, session)

    def drop_ticket(self, ticket: str, used: bool = False) -> None:
        """A prefetch reservation ends: converted into a demand request (used) or cancelled. Unknown tickets are ignored (idempotent)."""
        if ticket not in self.tickets:
            return
        index, generation, _ = self.tickets.pop(ticket)
        self.stats["prefetch_used" if used else "prefetch_cancelled"] += 1
        slot = self.slots[index]
        if slot.generation == generation:
            slot.tickets.discard(ticket)
            self._settle(slot)

    def session_tickets(self, session: str) -> list[tuple[str, str]]:
        """[(ticket, unit)] a session holds."""
        return [(t, self.slots[i].unit) for t, (i, g, s) in self.tickets.items() if s == session and self.slots[i].generation == g]

    def quarantine_session(self, session: str) -> list[int]:
        """A session ended without proof that its device work finished: its slots are never reused."""
        out = []
        for lease, (index, generation, owner) in list(self.leases.items()):
            if owner == session:
                del self.leases[lease]
                slot = self.slots[index]
                if slot.generation == generation:
                    slot.state = State.QUARANTINED
                    out.append(index)
        return out

    def quarantine_slot(self, slot: Slot) -> None:
        """The slot's memory may still be read or written by something that cannot be proven finished: never reuse it."""
        for lease, (index, generation, _) in list(self.leases.items()):
            if index == slot.index and generation == slot.generation:
                del self.leases[lease]
        for ticket, (index, generation, _) in list(self.tickets.items()):
            if index == slot.index and generation == slot.generation:
                del self.tickets[ticket]
        slot.readers.clear()
        slot.tickets.clear()
        if slot.failed is None:
            slot.failed = "quarantined"
        slot.state = State.QUARANTINED

    def end_session(self, session: str) -> None:
        """A session ended cleanly, or its process is verified gone: every lease and ticket of it is released."""
        for lease, (_, _, owner) in list(self.leases.items()):
            if owner == session:
                self.release(lease, session)
        for ticket, (_, _, owner) in list(self.tickets.items()):
            if owner == session:
                self.drop_ticket(ticket)

    def _settle(self, slot: Slot) -> None:
        """Retire a finished generation nobody holds any more. A fill in flight is left alone until it completes."""
        if slot.state in (State.READY, State.IN_USE) and (slot.failed is not None and not slot.readers and not slot.waiters or not slot.interest()):
            for t in list(slot.tickets):
                self.tickets.pop(t, None)
            slot.tickets.clear()
            slot.state = State.RETIRING                              # every reader reported completion (synchronous) or left its completion event in deps
            slot.unit, slot.failed = None, None
            slot.ready, slot.ready_handle = None, None               # the event itself stays in deps until the next fill is ordered after it
            slot.state = State.FREE
            self.stats["retired"] += 1
        elif slot.state == State.IN_USE and not slot.readers:
            slot.state = State.READY

    def describe(self) -> dict:
        return {"slots": [s.describe() for s in self.slots], "leases": len(self.leases), "tickets": len(self.tickets), **self.stats}
