"""Storage backends: how an owner allocates bytes and how another local process maps them.

  cpu        shared host memory; no CUDA. The contract-test backend (ordinary CI) with pseudo-devices "cpu", "cpu:0", "cpu:1", ...
  cuda_ipc   CUDA allocations mapped by other processes on the same GPU through CUDA inter-process memory handles. Required for every
             GPU mode; needs nothing beyond PyTorch.
Transfer of shard ranges between owners is in `peer.py` (one-sided copies from published peer allocations).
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
