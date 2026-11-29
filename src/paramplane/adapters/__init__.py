"""Model adapters: how a private model is built around shared weights (DESIGN.md §6).

  module(factory, ...) / huggingface(config, model_class, ...)   an ordinary nn.Module run with its own arithmetic (execution="model")
  bamba_stepping(config)                                         an explicit stepping forward for Bamba checkpoints: compact stored
                                                                 weights, fp32 arithmetic and state (execution="fp32_reference")
  prefix_units([...])                                            unit definitions from module paths, for Service.from_checkpoint(units=...)
"""
from .base import Adapter, prefix_units
from .module import ModuleAdapter, empty_parameters, huggingface, module

__all__ = ["Adapter", "ModuleAdapter", "module", "huggingface", "prefix_units", "empty_parameters", "bamba_stepping"]


def bamba_stepping(config, **kw):
    from .bamba import BambaStepping
    return BambaStepping(config, **kw)
