"""Adapter contract and unit helpers."""
from __future__ import annotations

import fnmatch
import re
from typing import Callable, Iterable

from ..errors import UnsupportedModel


class Adapter:
    """An adapter builds a private model around a session's weights.

    id          name and version, recorded in session reports
    executions  the execution policies it implements ("model", "fp32_reference")
    attach      (client, execution, prefetch_depth) -> the attached model
    It must bind every weight it uses through the client (resident tensors or `use` blocks), keep all mutable state private, and
    refuse what it does not cover."""

    id = "adapter/0"
    executions: tuple[str, ...] = ()

    def attach(self, client, execution: str, prefetch_depth: int):
        raise NotImplementedError


def _natural(s: str):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", s)]


def prefix_units(patterns: Iterable[str]) -> Callable[[list[str]], dict[str, list[str]]]:
    """Units from module paths, in execution order. A pattern is a module path; '*' matches one path component and expands to one
    unit per match, in natural order ('model.layers.*' -> model.layers.0, model.layers.1, ...). A unit holds every checkpoint tensor
    under its module path. Every tensor must fall in exactly one unit.

        Service.from_checkpoint(ckpt, placement, units=prefix_units(["model.embed_tokens", "model.layers.*", "model.norm", "lm_head"]))
    """
    patterns = list(patterns)

    def build(names: list[str]) -> dict[str, list[str]]:
        units: dict[str, list[str]] = {}
        for pat in patterns:
            depth = pat.count(".") + 1
            prefixes = sorted({".".join(n.split(".")[:depth]) for n in names if len(n.split(".")) > depth and fnmatch.fnmatchcase(".".join(n.split(".")[:depth]), pat)}, key=_natural)
            if not prefixes:
                raise UnsupportedModel(f"unit pattern {pat!r} matches no tensor of the checkpoint")
            for p in prefixes:
                if p in units:
                    raise UnsupportedModel(f"module {p!r} is matched by two unit patterns")
                units[p] = [n for n in names if n.startswith(p + ".")]
        covered = [n for v in units.values() for n in v]
        if len(covered) != len(set(covered)):
            raise UnsupportedModel("unit patterns overlap: a tensor falls in two units")
        left = sorted(set(names) - set(covered))
        if left:
            raise UnsupportedModel(f"{len(left)} tensors are in no unit (first: {left[:4]}); every tensor needs an execution boundary")
        return units

    return build
