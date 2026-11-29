"""CUDA backend: owner allocations mapped by other processes of the same host through CUDA inter-process memory handles (the mechanism
torch.multiprocessing uses for CUDA tensors, here between independently launched processes).

Rules that follow from CUDA, not from this package:
  * the exporting process must stay alive while any importer uses the memory;
  * an export is consumed by one import: a fresh export is made for every recipient;
  * mapped memory is writable by every process that maps it. Immutability is a contract checked by checksums, not enforced.
Devices are identified by GPU UUID. A process's ordinal for a GPU may differ from the exporter's (CUDA_VISIBLE_DEVICES); the import
translates the ordinal through the UUID and refuses a GPU this process cannot see.
"""
from __future__ import annotations

import torch

from ..errors import BackendUnavailable, IdentityMismatch


def _require_cuda():
    if not torch.cuda.is_available():
        raise BackendUnavailable("CUDA is not available in this process")


def gpu_uuid(index: int) -> str:
    return "GPU-" + str(torch.cuda.get_device_properties(index).uuid)


class CudaIpcBackend:
    name = "cuda_ipc"

    # ---- identity
    def resolve(self, device: str) -> str:
        """'cuda', 'cuda:N' or 'GPU-<uuid>' -> 'cuda:N' in this process."""
        _require_cuda()
        if device.startswith("GPU-"):
            for i in range(torch.cuda.device_count()):
                if gpu_uuid(i) == device:
                    return f"cuda:{i}"
            raise IdentityMismatch(f"{device} is not visible to this process")
        d = torch.device(device)
        index = d.index if d.index is not None else torch.cuda.current_device()
        if index >= torch.cuda.device_count():
            raise IdentityMismatch(f"{device} does not exist in this process ({torch.cuda.device_count()} GPUs visible)")
        return f"cuda:{index}"

    def identity(self, device: str) -> str:
        return gpu_uuid(torch.device(self.resolve(device)).index)

    def capacity(self, device: str) -> tuple[int, int]:
        free, total = torch.cuda.mem_get_info(torch.device(self.resolve(device)))
        return int(total), int(free)

    def torch_device(self, device: str) -> torch.device:
        return torch.device(self.resolve(device))

    # ---- storage
    def alloc(self, nbytes: int, device: str) -> torch.Tensor:
        return torch.empty(max(int(nbytes), 1), dtype=torch.uint8, device=self.resolve(device))[:int(nbytes)]

    def export(self, tensor: torch.Tensor) -> dict:
        from torch.multiprocessing import reductions
        base = tensor
        fn, args = reductions.reduce_tensor(base)
        if fn is not reductions.rebuild_cuda_tensor:
            raise BackendUnavailable("the tensor is not a CUDA tensor")
        return {"backend": "cuda_ipc", "uuid": gpu_uuid(tensor.device.index), "args": args}

    def import_(self, handle: dict, device: str | None = None) -> torch.Tensor:
        """Map an exported allocation. device (optional) must be the GPU the allocation lives on."""
        from torch.multiprocessing import reductions
        _require_cuda()
        local = self.resolve(handle["uuid"])
        if device is not None and self.resolve(device) != local:
            raise IdentityMismatch(f"the allocation lives on {handle['uuid']} ({local} here), not on {device}")
        args = list(handle["args"])
        args[6] = torch.device(local).index                           # the exporter's ordinal -> this process's ordinal of the same GPU
        return reductions.rebuild_cuda_tensor(*args)

    def sync(self, device: str) -> None:
        torch.cuda.synchronize(torch.device(self.resolve(device)))

    def close(self) -> None:
        return None
