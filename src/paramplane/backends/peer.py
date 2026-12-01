"""Peer transport: one-sided, asynchronous copies from the owners' published source buffers into a local slot (DESIGN.md §9, §17.3).

Each owner publishes its immutable source buffer once, at start. A requesting owner maps the others' buffers and from then on reads
them without any action of the publishing owner. A materialization is a set of copies submitted to explicit streams and a
completion token (an interprocess event) recorded after all of them:

    token = transport.materialize(slot, dst, copies, after=[...])     # returns at once; nothing waits for the device

  * every transfer stream of the slot first waits on `after` (the completion events of whoever may still read or write the slot's
    previous contents), so the overwrite is ordered on the device, not by a host wait;
  * copies from different source owners run on different streams (per slot and source), so sources are read concurrently and a slot
    that waits for a slow reader does not hold back the transfers of another slot. That is slots x owners streams on the owner's
    device; PyTorch hands streams out of a pool of 32 per device, so beyond that streams are shared (stricter ordering, same result);
  * the streams are joined on the slot's readiness stream and the token is recorded there. The token must be recorded before it is
    published: waiting on an event that was never recorded succeeds immediately.

Capabilities: one-sided (no per-request action at the source), not collective (no global request order), same host only. Every owner
process must see every owner GPU. On the host backend the same contract runs on threads, so it is testable without CUDA.
"""
from __future__ import annotations


class PeerTransport:
    name = "peer"
    capabilities = {"one_sided": True, "collective": False, "asynchronous": True, "same_host_only": True, "completion": "interprocess event"}

    collective_setup = False                                         # owners need no joint initialization before they load

    def __init__(self, backend, device: str, rank: int, n_owners: int = 1):
        self.backend, self.device, self.rank, self.n = backend, device, rank, n_owners
        self.sources: dict[int, object] = {}
        self._streams: dict[tuple, object] = {}
        self._per_source = backend.name != "cpu"                     # host threads gain nothing from a stream per source

    # ---- setup (the request path never talks to a peer)
    def bootstrap(self, ask_rank0=None, sizes=None) -> None:
        """Joint initialization of the owners, before any of them loads (nothing to do for peer mappings)."""

    def bootstrap_token(self):
        return None

    def alloc_source(self, nbytes: int):
        """The storage an owner loads its part of the checkpoint into."""
        return self.backend.alloc(nbytes, self.device)

    def publish(self, buffer) -> dict:
        return self.backend.export(buffer)

    def attach_local(self, buffer) -> None:
        self.sources[self.rank] = buffer

    def attach_peer(self, rank: int, handle: dict) -> int:
        """Make a peer's published source readable from here. -> the number of bytes it published."""
        self.sources[rank] = self.backend.import_(handle, None)      # the peer's allocation, mapped on the peer's device
        return int(self.sources[rank].numel())

    def _copy(self, slot: int, rank: int, dst, copies, stream) -> None:
        """Enqueue the copies of one source owner on a stream."""
        src = self.sources[rank]
        self.backend.copy_many(dst, src, copies, stream, self._source_stream(slot, src))

    # ---- streams
    def _stream(self, slot: int, key):
        k = (slot, key if self._per_source else None)
        if k not in self._streams:
            self._streams[k] = self.backend.stream_new(self.device)
        return self._streams[k]

    def _source_stream(self, slot: int, src):
        """The stream on a peer's device on which cross-device copies for this slot are enqueued (CUDA only)."""
        dev = getattr(src, "device", None)
        if not self._per_source or dev is None or dev.type != "cuda":
            return None
        k = (slot, "src", dev.index)
        if k not in self._streams:
            self._streams[k] = self.backend.stream_new(f"cuda:{dev.index}")
        return self._streams[k]

    # ---- materialization
    def materialize(self, slot: int, dst, copies, after=(), stall: float = 0.0, stage=None, split: dict | None = None):
        """Submit the copies that reconstruct a unit in `dst` and return the completion token of all of them. `after`: events that
        must complete on the device before the slot may be written. With `split` (a packed layout) the copies land in `stage`
        and one fused copy-out, ordered after all of them, writes the slot."""
        target = stage if split is not None else dst
        be = self.backend
        join = self._stream(slot, None)
        by: dict[int, list] = {}
        for c in copies:
            by.setdefault(c.rank, []).append(c)
        for ev in after:
            be.event_wait(ev, join)
        first = True
        for rank, cs in by.items():
            st = join if rank == self.rank else self._stream(slot, rank)     # local pieces ride on the readiness stream itself
            if st is not join:
                for ev in after:
                    be.event_wait(ev, st)
            if stall and first:
                be.stall(st, stall)
            first = False
            self._copy(slot, rank, target, cs, st)
            if st is not join:
                j = be.event_new(self.device, interprocess=False)
                be.event_record(j, st)
                be.event_wait(j, join)
                be.event_free(j)
        if stall and first:
            be.stall(join, stall)
        if split is not None:
            self._split(stage, dst, split, join)                     # on the readiness stream, which now waits for every transfer
        return self.barrier(slot)

    def _split(self, stage, dst, split: dict, stream) -> None:
        self.backend.split_copy(stage, dst, split, stream)

    def barrier(self, slot: int):
        """A token that completes after everything submitted for the slot so far (also used when a submission failed half-way)."""
        be = self.backend
        join = self._stream(slot, None)
        for k, st in list(self._streams.items()):
            if k[0] == slot and st is not join and not (len(k) == 3 and k[1] == "src"):
                j = be.event_new(self.device, interprocess=False)
                be.event_record(j, st)
                be.event_wait(j, join)
                be.event_free(j)
        token = be.event_new(self.device)
        be.event_record(token, join)
        return token

    def done(self, token) -> bool:
        return self.backend.event_done(token)

    def wait(self, token) -> None:
        self.backend.event_sync(token)

    def drain(self) -> None:
        """Wait for every transfer (setup, synchronous comparison mode, shutdown: never on the asynchronous request path)."""
        import torch
        for st in self._streams.values():
            if hasattr(st, "drain"):
                st.drain()
        self.backend.sync(self.device)
        for rank, src in self.sources.items():
            if rank != self.rank and getattr(src, "is_cuda", False):
                torch.cuda.synchronize(src.device)

    def release_peers(self) -> None:
        """Drop every mapping of another owner's memory (coordinated shutdown, phase one)."""
        self.drain()
        for rank in [r for r in self.sources if r != self.rank]:
            del self.sources[rank]
        for k in [k for k in self._streams if len(k) == 3 and k[1] == "src"]:
            del self._streams[k]

    def close(self) -> None:
        self.sources.clear()
        self._streams.clear()
