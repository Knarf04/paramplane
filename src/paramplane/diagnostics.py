"""Integrity checks and reports. A checksum detects a persistent change of stored bytes; it does not prove that shared memory was never
modified in between two checks, and it is not process isolation (DESIGN.md §11)."""
from __future__ import annotations

import torch

from .manifest import CHECK_MOD, Manifest


def checksum_tensor(buf: torch.Tensor, start: int = 0) -> tuple[int, int]:
    """Checksum of a uint8 tensor on any device; `start` = the absolute index of its first byte (for a range of a larger buffer, the
    weights continue from that index). Same definition as manifest.checksum_bytes."""
    if buf.dtype != torch.uint8 or buf.dim() != 1:
        raise ValueError("checksum_tensor takes a flat uint8 tensor")
    s1 = torch.zeros((), dtype=torch.int64, device=buf.device)
    s2 = torch.zeros((), dtype=torch.int64, device=buf.device)
    step = 1 << 24
    for a in range(0, buf.numel(), step):
        c = buf[a:a + step].to(torch.int64)
        w = torch.arange(start + a, start + a + c.numel(), device=buf.device, dtype=torch.int64) % CHECK_MOD + 1
        s1 = s1 + c.sum()
        s2 = s2 + (c * w).sum()                                       # int64 wrap-around equals arithmetic modulo 2**64
    return int(s1) % (1 << 64), int(s2) % (1 << 64)


def bytes_of(t: torch.Tensor) -> torch.Tensor:
    """A tensor's storage bytes as flat uint8 on its own device (no copy for a contiguous tensor)."""
    return t.contiguous().reshape(-1).view(torch.uint8) if t.numel() else torch.empty(0, dtype=torch.uint8, device=t.device)


def verify_tensors(manifest: Manifest, tensors: dict[str, torch.Tensor]) -> list[str]:
    """Names whose bytes do not carry the manifest's checksum, dtype or shape."""
    bad = []
    for name, t in tensors.items():
        spec = manifest.canonical(name)
        if t.dtype != spec.torch_dtype or tuple(t.shape) != spec.shape or checksum_tensor(bytes_of(t)) != spec.checksum:
            bad.append(name)
    return bad


def view(buf: torch.Tensor, offset: int, spec) -> torch.Tensor:
    """The tensor a spec describes, as a view of a uint8 buffer at a byte offset (no copy, stored dtype)."""
    if spec.nbytes == 0:
        return torch.empty(spec.shape, dtype=spec.torch_dtype, device=buf.device)
    return buf[offset:offset + spec.nbytes].view(spec.torch_dtype).reshape(spec.shape)
