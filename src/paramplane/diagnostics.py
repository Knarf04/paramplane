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


def percentiles(samples) -> dict:
    """Summary of a sequence of durations (seconds): count, mean, p50, p90, p99, max."""
    xs = sorted(samples)
    n = len(xs)
    if not n:
        return {"count": 0, "mean": None, "p50": None, "p90": None, "p99": None, "max": None}
    pick = lambda q: xs[min(n - 1, int(q * n))]
    return {"count": n, "mean": sum(xs) / n, "p50": pick(0.5), "p90": pick(0.9), "p99": pick(0.99), "max": xs[-1]}


def provenance(root: str | None = None) -> dict:
    """What a saved measurement needs to be tied to: the source (git commit, uncommitted files, a hash of the package's source files),
    library versions, the command line, the host and its GPUs by UUID, and the numeric settings of this process."""
    import hashlib
    import os
    import platform
    import subprocess
    import sys
    from . import precision
    here = os.path.dirname(os.path.abspath(__file__))
    root = root or os.path.dirname(os.path.dirname(here))
    h = hashlib.sha256()
    for base, _, files in sorted(os.walk(here)):
        for f in sorted(files):
            if f.endswith(".py"):
                h.update(os.path.relpath(os.path.join(base, f), here).encode())
                h.update(open(os.path.join(base, f), "rb").read())
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=root, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None
    versions = {"python": platform.python_version(), "torch": str(torch.__version__)}
    for mod in ("triton", "transformers", "safetensors", "numpy"):
        try:
            versions[mod] = str(__import__(mod).__version__)
        except Exception:
            versions[mod] = None
    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            gpus.append({"index": i, "name": p.name, "uuid": "GPU-" + str(p.uuid), "total_bytes": int(p.total_memory)})
    status_ = git("status", "--porcelain")
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": None if status_ is None else [l for l in status_.splitlines() if l],
            "package_source_sha256": h.hexdigest(), "versions": versions, "argv": list(sys.argv), "host": platform.node(), "gpus": gpus,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "numeric": precision.settings()}
