"""NVSHMEM transport: one-sided gets from the owners' symmetric heaps into a local slot (DESIGN.md §9, §17.4 step S4).

Same contract as the peer transport (`peer.py`): asynchronous materialization into a supplied destination, one completion token
(an interprocess event) per materialization, drain. What differs is where the source bytes live and how they are read:

  * the owners form one NVSHMEM job, one PE per owner (rank = PE). The job is bootstrapped without a launcher: rank 0 creates a
    unique id, the other owners fetch it over the control channel, and all call the collective init. Workers never join.
  * each owner loads its part of the checkpoint into a symmetric allocation. Allocation is collective, so every owner allocates
    the same size (the largest part; the difference is padding that is charged to the memory budget and never read).
  * a remote piece is read with `nvshmemx_getmem_on_stream(dst, symmetric address + offset, n, pe, stream)`: no action of the
    source owner, no matching call, any order. The destination is the ordinary CUDA allocation that workers map through CUDA IPC.
    On one host with a direct GPU-to-GPU path the operation is enqueued on the stream it is given, so an event recorded on that
    stream afterwards completes after the bytes have arrived; the token is built from such events exactly as in `peer.py`.

Rules found by running it (NVSHMEM 3.4.5, nvshmem4py 0.4.1, CUDA 13, A100 over NVLink):
  * every NVSHMEM call must be made with the owner's GPU as the thread's current CUDA device; with another device current the
    library aborts the process ("cuMemcpyAsync() failed"). PyTorch's current device is per thread, so each call sets it;
  * `NVSHMEM_REMOTE_TRANSPORT=none` selects the single-host path (set here unless the caller set it); `NVSHMEM_SYMMETRIC_SIZE`
    must cover the allocation and is set from the layout;
  * the library ends the process on errors it cannot handle; a failed get is not an exception.

Scope: one host, one owner per physical GPU. Multi-node transports of NVSHMEM are not used or tested here.
"""
from __future__ import annotations

import os
import threading

from ..errors import BackendUnavailable, IdentityMismatch
from .peer import PeerTransport

SLACK = 64 << 20                                                    # symmetric heap beyond the one allocation (library bookkeeping)


class NvshmemTransport(PeerTransport):
    name = "nvshmem"
    capabilities = {"one_sided": True, "collective": False, "asynchronous": True, "same_host_only": True, "completion": "interprocess event",
                    "collective_setup": True}
    collective_setup = True                                          # init, allocation and teardown are joint operations of all owners

    def __init__(self, backend, device: str, rank: int, n_owners: int = 1):
        super().__init__(backend, device, rank, n_owners)
        if backend.name != "cuda_ipc":
            raise BackendUnavailable("the NVSHMEM transport needs CUDA devices")
        self._uid = None
        self._uid_ready = threading.Event()
        self._tensor = None
        self._ptr = 0
        self._size = 0
        self._up = False
        self._nv = self._b = self._nvt = None

    # ---- the current device, for every call into the library
    def _here(self):
        import torch
        return torch.cuda.device(self.backend.torch_device(self.device))

    # ---- setup
    def bootstrap_token(self):
        """Rank 0, for the other owners: the job's unique id (blocks until rank 0 has created it)."""
        if not self._uid_ready.wait(600.0):
            raise BackendUnavailable("owner 0 has not created the NVSHMEM unique id")
        return self._uid

    def bootstrap(self, ask_rank0=None, sizes=None) -> None:
        """Join the NVSHMEM job. ask_rank0: () -> the unique id bytes from owner 0 (used by every other rank).
        sizes: bytes per owner of the source layout (the symmetric allocation has the largest size on every owner)."""
        import numpy as np
        import torch
        try:
            import nvshmem.bindings as b
            import nvshmem.core as nv
            from cuda.core import Device
            from nvshmem.core.interop import torch as nvt
        except Exception as e:                                       # optional dependency
            raise BackendUnavailable(f"the NVSHMEM transport needs the nvshmem4py bindings and cuda.core ({type(e).__name__}: {e})") from e
        self._nv, self._b, self._nvt = nv, b, nvt
        self._size = max(int(max(sizes)), 64)
        os.environ.setdefault("NVSHMEM_REMOTE_TRANSPORT", "none")
        os.environ["NVSHMEM_SYMMETRIC_SIZE"] = str(self._size + SLACK)
        dev = self.backend.torch_device(self.device)
        torch.zeros(1, device=dev)                                   # the device's primary context exists and is the one PyTorch uses
        with self._here():
            cdev = Device(dev.index)
            cdev.set_current()
            if self.rank == 0:
                uid = nv.get_unique_id()
                self._uid = uid._data.tobytes()
                self._uid_ready.set()
            else:
                uid = nv.get_unique_id(empty=True)
                raw = ask_rank0()
                view = uid._data.view(np.int8)
                if len(raw) != view.size:
                    raise IdentityMismatch("owner 0 sent an NVSHMEM unique id of another size (different library versions?)")
                view[:] = np.frombuffer(raw, dtype=np.int8)
            nv.init(device=cdev, uid=uid, rank=self.rank, nranks=self.n, initializer_method="uid")     # collective: returns when every owner has joined
            if int(b.my_pe()) != self.rank or int(b.n_pes()) != self.n:
                raise IdentityMismatch(f"NVSHMEM reports PE {b.my_pe()} of {b.n_pes()}, expected owner {self.rank} of {self.n}")
            self._up = True
            self._tensor = nvt.bytetensor((self._size,), dtype=torch.uint8)      # collective allocation: the same size on every owner
            buf, _, _ = nvt.tensor_get_buffer(self._tensor)
            self._ptr = int(buf.handle)
            if self._tensor.device != dev or self._tensor.data_ptr() != self._ptr:
                raise BackendUnavailable("the NVSHMEM symmetric allocation is not on this owner's device")

    def alloc_source(self, nbytes: int):
        if self._tensor is None:
            raise BackendUnavailable("the NVSHMEM job was not bootstrapped before loading")
        if nbytes > self._size:
            raise BackendUnavailable(f"this owner's part ({nbytes} bytes) exceeds the symmetric allocation ({self._size})")
        return self._tensor[:nbytes]

    def publish(self, buffer) -> dict:
        return {"backend": "nvshmem", "symmetric_address": self._ptr, "allocation": self._size, "nbytes": int(buffer.numel())}

    def attach_peer(self, rank: int, handle: dict) -> int:
        """Nothing is mapped per peer: its bytes are addressed by this owner's symmetric address and the peer's PE number."""
        if handle.get("backend") != "nvshmem" or handle.get("allocation") != self._size:
            raise IdentityMismatch(f"peer owner {rank} published {handle.get('backend')} storage of {handle.get('allocation')} bytes, expected nvshmem / {self._size}")
        with self._here():
            if not self._b.ptr(self._ptr, rank):                     # no direct path to that PE's heap from this GPU
                raise BackendUnavailable(f"NVSHMEM reports no direct GPU path from owner {self.rank} to owner {rank}; only the single-host direct path is supported")
        self.sources[rank] = None
        return int(handle["nbytes"])

    # ---- materialization
    def _copy(self, slot: int, rank: int, dst, copies, stream) -> None:
        if rank == self.rank:
            return super()._copy(slot, rank, dst, copies, stream)
        base, src, s, get = dst.data_ptr(), self._ptr, stream.cuda_stream, self._b.getmem_on_stream
        with self._here():
            for c in copies:
                get(base + c.dst, src + c.src, c.nbytes, rank, s)    # one-sided: PE `rank` does nothing

    def _split(self, stage, dst, split: dict, stream) -> None:
        with self._here():
            self.backend.split_copy(stage, dst, split, stream)

    def drain(self) -> None:
        self.backend.sync(self.device)

    def release_peers(self) -> None:
        self.drain()

    def close(self) -> None:
        """Collective teardown: every owner frees its allocation and leaves the job (they do so together at shutdown)."""
        self._streams.clear()
        self.sources.clear()
        if self._up:
            self._up = False
            with self._here():
                t, self._tensor = self._tensor, None
                if t is not None:
                    self._nvt.free_tensor(t)
                self._nv.finalize()
