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

    def memory(self, device: str) -> dict:
        """This process's allocator view of a device (not the device's physical use, which includes every process and context)."""
        d = torch.device(self.resolve(device))
        return {"allocated": int(torch.cuda.memory_allocated(d)), "reserved": int(torch.cuda.memory_reserved(d)), "max_allocated": int(torch.cuda.max_memory_allocated(d))}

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

    # ---- streams and events
    def stream_new(self, device: str):
        return torch.cuda.Stream(device=torch.device(self.resolve(device)))

    def current_stream(self, device: str):
        return torch.cuda.current_stream(torch.device(self.resolve(device)))

    def copy_many(self, dst: torch.Tensor, src: torch.Tensor, copies, stream=None, src_stream=None) -> None:
        """Enqueue copies of byte ranges (objects with src, dst, nbytes) of one source buffer into a destination buffer. Nothing here
        waits for the device. Same device: the copies run on `stream`. Across devices PyTorch enqueues each copy on the source
        device's current stream, after a barrier on the destination device's current stream, and makes the destination stream wait
        for it; both current streams are therefore set here (they are per thread) and restored afterwards."""
        if stream is None:
            for c in copies:
                dst[c.dst:c.dst + c.nbytes].copy_(src[c.src:c.src + c.nbytes])
            return
        prev = torch.cuda.current_device()
        cross = src.device != dst.device
        if cross and src_stream is not None:
            torch.cuda.set_stream(src_stream)
        torch.cuda.set_stream(stream)
        try:
            for c in copies:
                dst[c.dst:c.dst + c.nbytes].copy_(src[c.src:c.src + c.nbytes])
        finally:
            if cross and src_stream is not None:
                torch.cuda.set_stream(torch.cuda.default_stream(src.device))
            torch.cuda.set_stream(torch.cuda.default_stream(dst.device))
            torch.cuda.set_device(prev)

    def split_copy(self, stage: torch.Tensor, dst: torch.Tensor, plan: dict, stream=None) -> None:
        """The copy-out of a packed unit, enqueued on `stream`: one fused operation from the staging buffer's (owners, block) view
        to every tensor's place in the slot (FSDP2's `split_with_sizes_copy`)."""
        rows, S = plan["rows"], plan["row_bytes"]
        outs = [dst[o:o + n].view(rows, -1) for o, n in plan["outs"]]
        if stream is None:
            torch.split_with_sizes_copy(stage[:rows * S].view(rows, S), plan["sizes"], dim=1, out=outs)
            return
        with torch.cuda.stream(stream):
            torch.split_with_sizes_copy(stage[:rows * S].view(rows, S), plan["sizes"], dim=1, out=outs)

    def stall(self, stream, amount: float) -> None:
        """Test hook: enqueue `amount` large matrix products on a stream, delaying the work that follows on it."""
        n = int(amount)
        if n <= 0:
            return
        with torch.cuda.stream(stream):
            a = torch.randn(3072, 3072, device=stream.device)
            for _ in range(n):
                a = (a @ a).clamp_(-1.0, 1.0)

    def event_new(self, device: str | None = None, interprocess: bool = True):
        return torch.cuda.Event(enable_timing=False, blocking=False, interprocess=interprocess)

    def event_record(self, ev, stream=None) -> None:
        ev.record(stream) if stream is not None else ev.record()

    def event_export(self, ev) -> dict:
        """Only a recorded event may be exported: a wait on an event that was never recorded succeeds at once."""
        return {"backend": "cuda_ipc", "event": ev.ipc_handle()}

    def event_import(self, handle: dict, device: str | None = None):
        return torch.cuda.Event.from_ipc_handle(torch.device(self.resolve(device)), handle["event"])

    def event_done(self, ev) -> bool:
        return bool(ev.query())

    def event_wait(self, ev, stream=None, alive=None, timeout: float | None = None) -> None:
        """Order what follows on `stream` after the event, on the device: the host does not wait."""
        (stream if stream is not None else torch.cuda.current_stream()).wait_event(ev)

    def event_sync(self, ev, timeout: float | None = None) -> None:
        ev.synchronize()                                             # waits for this event only, not for the device

    def event_free(self, ev) -> None:
        return None                                                  # destroyed with the last reference

    def event_forget(self, handle: dict) -> None:
        return None

    def close(self) -> None:
        return None
