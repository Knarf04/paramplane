"""Numerical policy (DESIGN.md §7). Storage and execution precision are separate axes.

  storage    "checkpoint"       every tensor keeps the dtype and bytes the checkpoint stores; transport converts nothing
  execution  "model"            the model's own arithmetic, with the process's settings recorded
             "fp32_reference"   an adapter that declares it runs fp32 arithmetic from compact stored weights (temporary upcasts)
An adapter lists the executions it implements; anything else is rejected, never approximated.
"""
from __future__ import annotations

import os

import torch

from .errors import UnsupportedPrecision

STORAGE = ("checkpoint",)
EXECUTION = ("model", "fp32_reference")


def check(storage: str = "checkpoint", execution: str = "model", supported: tuple[str, ...] = EXECUTION) -> None:
    if storage not in STORAGE:
        raise UnsupportedPrecision(f"storage policy {storage!r} is not supported (only 'checkpoint': bytes as stored)")
    if execution not in EXECUTION:
        raise UnsupportedPrecision(f"unknown execution policy {execution!r}")
    if execution not in supported:
        raise UnsupportedPrecision(f"this adapter does not implement execution={execution!r} (it implements {list(supported)})")


def settings() -> dict:
    """The settings that decide how tensors are multiplied in this process. Recorded with every session; never changed here."""
    b = torch.backends
    return {"torch": str(torch.__version__), "matmul_tf32": bool(b.cuda.matmul.allow_tf32), "cudnn_tf32": bool(b.cudnn.allow_tf32),
            "cudnn_enabled": bool(b.cudnn.enabled), "cudnn_benchmark": bool(b.cudnn.benchmark), "cudnn_deterministic": bool(b.cudnn.deterministic),
            "float32_matmul_precision": torch.get_float32_matmul_precision(), "autocast": bool(torch.is_autocast_enabled()),
            "triton_f32_default": os.environ.get("TRITON_F32_DEFAULT")}
