"""Host shared-memory backend. Byte-exact stand-in for GPU storage: every protocol, lifecycle and reconstruction path can be tested
without CUDA. Pseudo-devices 'cpu:0', 'cpu:1', ... have distinct identities, so placement and routing logic is exercised too.
Allocations are files under /dev/shm mapped into each process; the allocating process removes them when it closes."""
from __future__ import annotations

import mmap
import os
import uuid

import torch

SHM_DIR = "/dev/shm"


class CpuBackend:
    name = "cpu"

    def __init__(self):
        self._maps: list[mmap.mmap] = []
        self._owned: list[str] = []
        self._names: dict[int, tuple[str, int]] = {}
        self._keep: list[torch.Tensor] = []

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

    def close(self) -> None:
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
