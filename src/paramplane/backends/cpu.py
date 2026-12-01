"""Host shared-memory backend. Byte-exact stand-in for GPU storage: every protocol, lifecycle and reconstruction path can be tested
without CUDA. Pseudo-devices 'cpu:0', 'cpu:1', ... have distinct identities, so placement and routing logic is exercised too.
Allocations are files under /dev/shm mapped into each process; the allocating process removes them when it closes."""
from __future__ import annotations

import mmap
import os
import queue
import threading
import time
import uuid

import torch

from ..errors import OwnerLost

SHM_DIR = "/dev/shm"


class CpuStream:
    """An ordered queue of work with its own thread: the host stand-in for a CUDA stream. Work submitted to it runs later, in order,
    so a publication can precede the completion of the transfer it announces, as on a GPU."""

    def __init__(self, name: str = "paramplane-cpu-stream"):
        self._q: queue.Queue = queue.Queue()
        self._t = threading.Thread(target=self._run, daemon=True, name=name)
        self._t.start()

    def _run(self) -> None:
        while True:
            fn = self._q.get()
            if fn is None:
                return
            try:
                fn()
            except Exception:                                        # a failed task must not end the stream: later completions depend on it
                import traceback
                traceback.print_exc()

    def submit(self, fn) -> None:
        self._q.put(fn)

    def drain(self) -> None:
        done = threading.Event()
        self._q.put(done.set)
        done.wait()

    def close(self) -> None:
        self._q.put(None)
        self._t.join(timeout=10)


class CpuEvent:
    """A completion marker other processes can observe: one byte in a file under /dev/shm (0 = pending, 1 = complete). The creating
    process removes the file; a file that is gone means its creator has finished with it or has ended."""

    def __init__(self, path: str, own: bool):
        self.path, self.own = path, own


class CpuBackend:
    name = "cpu"

    def __init__(self):
        self._maps: list[mmap.mmap] = []
        self._owned: list[str] = []
        self._names: dict[int, tuple[str, int]] = {}
        self._keep: list[torch.Tensor] = []
        self._streams: list[CpuStream] = []

    # ---- identity
    def resolve(self, device: str) -> str:
        return device

    def identity(self, device: str) -> str:
        return device

    def capacity(self, device: str) -> tuple[int, int]:
        page = os.sysconf("SC_PAGE_SIZE")
        return page * os.sysconf("SC_PHYS_PAGES"), page * os.sysconf("SC_AVPHYS_PAGES")

    def torch_device(self, device: str) -> torch.device:
        return torch.device("cpu")

    def memory(self, device: str) -> dict:
        n = sum(size for _, size in self._names.values())
        return {"allocated": n, "reserved": n, "max_allocated": n}

    # ---- storage
    def _map(self, path: str, nbytes: int, create: bool) -> torch.Tensor:
        if nbytes == 0:
            return torch.empty(0, dtype=torch.uint8)
        fd = os.open(path, os.O_RDWR | (os.O_CREAT | os.O_EXCL if create else 0), 0o600)
        try:
            if create:
                os.ftruncate(fd, nbytes)
            m = mmap.mmap(fd, nbytes)
        finally:
            os.close(fd)
        self._maps.append(m)
        return torch.frombuffer(m, dtype=torch.uint8, count=nbytes)

    def alloc(self, nbytes: int, device: str) -> torch.Tensor:
        path = os.path.join(SHM_DIR, f"paramplane-{os.getpid()}-{uuid.uuid4().hex}")
        t = self._map(path, int(nbytes), create=True)
        if nbytes:
            self._owned.append(path)
        self._names[id(t)] = (path, int(nbytes))
        self._keep.append(t)
        return t

    def export(self, tensor: torch.Tensor) -> dict:
        path, n = self._names[id(tensor)]
        return {"backend": "cpu", "path": path, "nbytes": n}

    def import_(self, handle: dict, device: str | None = None) -> torch.Tensor:
        return self._map(handle["path"], handle["nbytes"], create=False)

    def sync(self, device: str) -> None:
        return None

    # ---- streams and events (the contract of the CUDA backend, on host threads)
    def stream_new(self, device: str):
        st = CpuStream()
        self._streams.append(st)
        return st

    def current_stream(self, device: str):
        return None                                                  # the calling thread: its work is synchronous

    def copy_many(self, dst: torch.Tensor, src: torch.Tensor, copies, stream=None, src_stream=None) -> None:
        """Copy byte ranges (objects with src, dst, nbytes) of one source buffer into a destination buffer, in order, on a stream."""
        def run():
            for c in copies:
                dst[c.dst:c.dst + c.nbytes].copy_(src[c.src:c.src + c.nbytes])
        run() if stream is None else stream.submit(run)

    def split_copy(self, stage: torch.Tensor, dst: torch.Tensor, plan: dict, stream=None) -> None:
        """The copy-out of a packed unit: one fused operation from the staging buffer's (owners, block) view to every tensor's
        place in the slot (FSDP2's `split_with_sizes_copy`)."""
        rows, S = plan["rows"], plan["row_bytes"]

        def run():
            torch.split_with_sizes_copy(stage[:rows * S].view(rows, S), plan["sizes"], dim=1, out=[dst[o:o + n].view(rows, -1) for o, n in plan["outs"]])
        run() if stream is None else stream.submit(run)

    def stall(self, stream, amount: float) -> None:
        """Test hook: delay the work that follows on a stream by `amount` seconds."""
        if amount:
            (stream.submit(lambda: time.sleep(amount)) if stream is not None else time.sleep(amount))

    def event_new(self, device: str | None = None, interprocess: bool = True) -> CpuEvent:
        path = os.path.join(SHM_DIR, f"paramplane-{os.getpid()}-ev-{uuid.uuid4().hex}")
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        os.write(fd, b"\0")
        os.close(fd)
        return CpuEvent(path, True)

    def event_record(self, ev: CpuEvent, stream=None) -> None:
        def mark():
            try:
                fd = os.open(ev.path, os.O_WRONLY)
                try:
                    os.pwrite(fd, b"\1", 0)
                finally:
                    os.close(fd)
            except FileNotFoundError:
                pass
        mark() if stream is None else stream.submit(mark)

    def event_export(self, ev: CpuEvent) -> dict:
        return {"backend": "cpu", "path": ev.path}

    def event_import(self, handle: dict, device: str | None = None) -> CpuEvent:
        return CpuEvent(handle["path"], False)

    def event_done(self, ev: CpuEvent) -> bool:
        try:
            fd = os.open(ev.path, os.O_RDONLY)
        except FileNotFoundError:
            return True                                              # the creator released it: nothing of it is pending
        try:
            return os.pread(fd, 1, 0) == b"\1"
        finally:
            os.close(fd)

    def _block(self, ev: CpuEvent, alive=None, timeout: float | None = None) -> None:
        end = None if timeout is None else time.monotonic() + timeout
        n = 0
        while True:
            if not os.path.exists(ev.path):
                if alive is None:
                    return
                raise OwnerLost("the process that announced a transfer is gone before the transfer completed")
            if self.event_done(ev):
                return
            n += 1
            if alive is not None and n % 200 == 0 and not alive():
                raise OwnerLost("the process that announced a transfer is gone before the transfer completed")
            if end is not None and time.monotonic() > end:
                raise OwnerLost(f"a transfer did not complete within {timeout:.0f}s")
            time.sleep(0.0002 if n < 50 else 0.001)

    def event_wait(self, ev: CpuEvent, stream=None, alive=None, timeout: float | None = None) -> None:
        """Order what follows on `stream` after the event. stream None is the calling thread, whose work is synchronous: it waits
        here (the host equivalent of a compute stream waiting on a GPU event). `alive` makes a vanished creator an error."""
        if stream is None:
            self._block(ev, alive, timeout)
        else:
            stream.submit(lambda: self._block(ev, alive, timeout))

    def event_sync(self, ev: CpuEvent, timeout: float | None = None) -> None:
        self._block(ev, None, timeout)

    def event_free(self, ev: CpuEvent) -> None:
        if ev.own:
            try:
                os.unlink(ev.path)
            except FileNotFoundError:
                pass

    def event_forget(self, handle: dict) -> None:
        """Remove what a process that ended without cleaning up left behind for an exported event."""
        try:
            os.unlink(handle["path"])
        except (FileNotFoundError, KeyError, TypeError):
            pass

    def close(self) -> None:
        for st in self._streams:
            st.close()
        self._streams = []
        self._keep = []
        self._names.clear()
        for path in self._owned:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
        self._owned = []
        for m in self._maps:
            try:
                m.close()
            except BufferError:
                pass                                                 # a tensor view is still alive here; the mapping goes with the process
        self._maps = []
