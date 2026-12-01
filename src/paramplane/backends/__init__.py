"""Storage backends: how an owner allocates bytes and how another local process maps them.

  cpu        shared host memory; no CUDA. The contract-test backend (ordinary CI) with pseudo-devices "cpu", "cpu:0", "cpu:1", ...
  cuda_ipc   CUDA allocations mapped by other processes on the same GPU through CUDA inter-process memory handles. Required for every
             GPU mode; needs nothing beyond PyTorch.
Transfer of shard pieces between owners is in `peer.py`: one-sided asynchronous copies from published peer allocations, with a
completion token per materialization (`transport_for`). `nvshmem.py` is the same contract over NVSHMEM one-sided gets from the
owners' symmetric heaps (optional: needs the nvshmem4py bindings; workers never join the NVSHMEM job).
"""
from __future__ import annotations

from ..errors import BackendUnavailable


def backend_for(device: str):
    """The storage backend of a device name ('cpu', 'cpu:N', 'cuda', 'cuda:N', 'GPU-<uuid>')."""
    if device == "cpu" or device.startswith("cpu:"):
        from .cpu import CpuBackend
        return CpuBackend()
    if device.startswith("cuda") or device.startswith("GPU-"):
        from .cuda_ipc import CudaIpcBackend
        return CudaIpcBackend()
    raise BackendUnavailable(f"no storage backend for device {device!r}")


TRANSPORTS = ("peer", "nvshmem")


def transport_for(name: str, backend, device: str, rank: int, n_owners: int = 1):
    """The transfer backend of a sharded owner."""
    if name == "peer":
        from .peer import PeerTransport
        return PeerTransport(backend, device, rank, n_owners)
    if name == "nvshmem":
        from .nvshmem import NvshmemTransport
        return NvshmemTransport(backend, device, rank, n_owners)
    raise BackendUnavailable(f"sharded transfer backend {name!r} is not implemented (available: {TRANSPORTS})")


def transport_available(name: str) -> str | None:
    """None when the transfer backend can be used in this installation, else the reason it cannot (checked without initializing CUDA)."""
    if name == "peer":
        return None
    if name == "nvshmem":
        import importlib.util
        try:
            missing = [m for m in ("nvshmem", "cuda.core") if importlib.util.find_spec(m) is None]
        except (ImportError, ValueError):
            missing = ["cuda.core"]
        return f"the NVSHMEM Python bindings are not installed (missing: {missing}; install nvshmem4py for your CUDA version)" if missing else None
    return f"sharded transfer backend {name!r} is not implemented (available: {TRANSPORTS})"
