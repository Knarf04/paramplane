"""Generic adapter for an ordinary nn.Module (DESIGN.md §6): the model's own forward, its own arithmetic (execution="model").

Resident modes: every parameter of the private skeleton is bound once to the shared tensors. Buffers are private to each worker
(a copy initialised from the checkpoint when it stores them) unless declared immutable with `shared_buffers`. An output that is a view
of the weights is refused.
Streaming mode: each unit is a submodule; its tensors are bound when that submodule is called and replaced by placeholders when the
call returns (forward hooks); outside that call the weight is unbound (None). This is correct only when every weight is read inside
the call of the submodule that owns it. A parent that reads `child.weight` directly, or calls a child's `.forward()` bypassing
`__call__`, is not covered and must use an explicit adapter; such a model fails on the unbound weight instead of computing with a
stale one.

The attached model refuses what would replace, convert or export shared weights: `.to()` and dtype casts, `load_state_dict`,
`train()`, `requires_grad_`, `state_dict()`. It runs under inference mode; gradients are not supported.
"""
from __future__ import annotations

import fnmatch
import threading
from contextlib import contextmanager
from typing import Callable

import torch
from torch import nn

from ..errors import UnsupportedModel
from .base import Adapter


@contextmanager
def empty_parameters():
    """Build a model skeleton without allocating or initialising its parameters: inside the block every registered parameter is put on
    the meta device; buffers are created normally. (Process-wide patch of nn.Module.register_parameter; not for concurrent threads.)"""
    old = nn.Module.register_parameter

    def register(self, name, param):
        old(self, name, param)
        if param is not None:
            self._parameters[name] = nn.Parameter(torch.empty(param.shape, dtype=param.dtype, device="meta"), requires_grad=False)

    nn.Module.register_parameter = register
    try:
        yield
    finally:
        nn.Module.register_parameter = old


def _owner_of(model: nn.Module, name: str) -> tuple[nn.Module, str]:
    path, _, leaf = name.rpartition(".")
    return (model.get_submodule(path) if path else model), leaf


def _aliases(obj, ptrs: set) -> bool:
    """Whether any tensor reachable in an output uses one of the storages. Walks tensors, lists, tuples, sets, dicts and the attributes
    of plain objects (dict-like model outputs included) to any depth, visiting each container once (cycles end). There is no depth at
    which an uninspected branch is assumed safe."""
    seen: set[int] = set()
    stack = [obj]
    while stack:
        o = stack.pop()
        if torch.is_tensor(o):
            if o.numel() > 0 and o.device.type != "meta" and o.untyped_storage().data_ptr() in ptrs:
                return True
            continue
        if o is None or isinstance(o, (str, bytes, int, float, bool, complex, nn.Module)) or id(o) in seen:
            continue
        seen.add(id(o))
        if isinstance(o, dict):
            stack.extend(o.values())
        elif isinstance(o, (list, tuple, set, frozenset)):
            stack.extend(o)
        elif hasattr(o, "__dict__"):
            stack.extend(vars(o).values())
    return False


def _blocked(what: str):
    def fn(*a, **k):
        raise UnsupportedModel(f"{what} is not allowed on a model attached to shared weights (it would replace, convert or export them)")
    return fn


class AttachedModule:
    """A private nn.Module whose weights belong to an owner. Call it like the model; `module` is the underlying nn.Module."""

    def __init__(self, model: nn.Module, client, adapter: "ModuleAdapter", prefetch_depth: int):
        self.module, self.client, self.adapter, self.prefetch_depth = model, client, adapter, prefetch_depth
        self._busy = threading.Lock()
        self._hooks: list = []
        self._open: dict[str, object] = {}
        self._shapes: dict[str, tuple] = {}
        self._arena_ptr = None
        self.streaming = client.streaming
        man = client.manifest
        params = dict(model.named_parameters(remove_duplicate=False))
        buffers = dict(model.named_buffers(remove_duplicate=False))
        names = set(man.names())
        missing = sorted(n for n in params if n not in names)
        if missing:
            raise UnsupportedModel(f"the checkpoint has no tensor for {len(missing)} model parameters (first: {missing[:4]})")
        extra = sorted(names - set(params) - set(buffers))
        if extra and adapter.strict:
            raise UnsupportedModel(f"{len(extra)} checkpoint tensors are not parameters or buffers of the model (first: {extra[:4]}); pass strict=False to leave them unused")
        stored_buffers = sorted(set(buffers) & names)
        shared_buffers = {n for n in stored_buffers if any(fnmatch.fnmatchcase(n, pat) for pat in adapter.shared_buffers)}
        unknown = [pat for pat in adapter.shared_buffers if not any(fnmatch.fnmatchcase(n, pat) for n in stored_buffers)]
        if unknown:
            raise UnsupportedModel(f"shared_buffers patterns match no stored buffer: {unknown}")
        # A buffer stored in the checkpoint is not thereby immutable (persistence is about serialization). Unless the caller declares
        # it immutable, each worker gets its own copy initialised from the checkpoint; only parameters and declared buffers are shared.
        self._private_stored = [n for n in stored_buffers if n not in shared_buffers]
        self._bound = sorted(set(params) | shared_buffers)
        self._is_param = {n: n in params for n in self._bound}
        for n in self._bound + self._private_stored:
            have = params[n] if n in params else buffers[n]
            spec = man.canonical(n)
            if tuple(have.shape) != spec.shape:
                raise UnsupportedModel(f"{n}: the model expects shape {tuple(have.shape)}, the checkpoint stores {spec.shape}")
            self._shapes[n] = (spec.shape, spec.torch_dtype)
        dev = client.backend.torch_device(client.device)
        for n, b in buffers.items():                                  # buffers the checkpoint does not store are private state
            if n in names:
                continue
            mod, leaf = _owner_of(model, n)
            if b.device.type == "meta":
                if adapter.buffer_init is None:
                    raise UnsupportedModel(f"buffer {n!r} is not in the checkpoint and the skeleton left it unallocated; pass buffer_init to create it")
                b = adapter.buffer_init(n)
            mod._buffers[leaf] = b.detach().clone().to(dev)
        model.eval()
        if self.streaming:
            self._install_units()
            for n in self._bound:
                self._place(n, None)
            unit_of = {n: u for u, ns in man.units.items() for n in ns}
            for u in dict.fromkeys(unit_of[n] for n in self._private_stored):      # private copies of stored buffers, one lease per unit
                with client.use(u) as w:
                    for n in self._private_stored:
                        if unit_of[n] == u:
                            mod, leaf = _owner_of(model, n)
                            mod._buffers[leaf] = w[n].detach().clone()
        else:
            w = client.resident()
            for n in self._bound:
                self._place(n, w[n])
            for n in self._private_stored:
                mod, leaf = _owner_of(model, n)
                mod._buffers[leaf] = w[n].detach().clone()
            self._arena_ptr = client._arena.untyped_storage().data_ptr() if client._arena.numel() else None
        for meth in ("to", "cuda", "cpu", "half", "float", "double", "bfloat16", "type", "load_state_dict", "requires_grad_", "state_dict", "share_memory", "apply"):
            setattr(model, meth, _blocked(f"model.{meth}()"))
        model.train = lambda mode=True: model if not mode else _blocked("model.train()")()

    # ---- binding
    def _place(self, name: str, tensor) -> None:
        """Bind a shared tensor, or (None) leave the name unbound. An unbound weight is None, so any use outside its unit's call fails
        at once (a meta-device placeholder would let some operations 'succeed' with an empty result)."""
        mod, leaf = _owner_of(self.module, name)
        if self._is_param[name]:
            mod._parameters[leaf] = None if tensor is None else nn.Parameter(tensor, requires_grad=False)
        else:
            mod._buffers[leaf] = tensor

    def _install_units(self) -> None:
        man = self.client.manifest
        order = list(man.units)
        bound = set(self._bound)
        covered: set[str] = set()
        paths = {}
        for unit in order:
            path = self.adapter.unit_modules.get(unit, unit) if self.adapter.unit_modules else unit
            try:
                mod = self.module.get_submodule(path)
            except AttributeError:
                raise UnsupportedModel(f"unit {unit!r}: the model has no submodule {path!r}; pass unit_modules to name each unit's module") from None
            stored = bound | set(self._private_stored)
            under = {n for n in bound if n.startswith(path + ".")}
            if under != set(man.units[unit]) & bound or set(man.units[unit]) - stored:
                raise UnsupportedModel(f"unit {unit!r} must hold exactly the checkpoint tensors under module {path!r}")
            paths[unit] = path
            covered |= under
        for a in paths.values():
            for b in paths.values():
                if a != b and b.startswith(a + "."):
                    raise UnsupportedModel(f"unit modules {a!r} and {b!r} are nested: execution boundaries must not overlap")
        if covered != bound:
            raise UnsupportedModel(f"{len(bound - covered)} model tensors are in no unit (first: {sorted(bound - covered)[:4]})")
        for i, unit in enumerate(order):
            nxt = order[i + 1] if i + 1 < len(order) else None
            mod = self.module.get_submodule(paths[unit])
            self._hooks.append(mod.register_forward_pre_hook(self._pre(unit, nxt)))
            self._hooks.append(mod.register_forward_hook(self._post(unit), always_call=True))

    def _pre(self, unit: str, nxt: str | None):
        def hook(mod, args):
            if unit in self._open:
                raise UnsupportedModel(f"unit {unit!r} was entered again while in use: recursive use of a boundary is not supported")
            ctx = self.client.use(unit)
            tensors = ctx.__enter__()
            self._open[unit] = (ctx, {t.untyped_storage().data_ptr() for t in tensors.values() if t.numel()})
            for n, t in tensors.items():
                if n in self._is_param:
                    self._place(n, t)
            if nxt is not None and self.prefetch_depth:
                self.client.prefetch(nxt)                            # a hint: the next boundary in declared order
        return hook

    def _post(self, unit: str):
        def hook(mod, args, output):
            entry = self._open.pop(unit, None)
            if entry is None:
                return
            ctx, ptrs = entry
            for n in self.client.manifest.units[unit]:
                if n in self._is_param:
                    self._place(n, None)                             # no binding outlives the lease
            escaped = _aliases(output, ptrs)
            ctx.__exit__(None, None, None)
            if escaped:
                raise UnsupportedModel(f"unit {unit!r} returned a tensor that is a view of its leased weights; the slot is reused after the call, so the "
                                       "value would change under the caller. Return a copy (for example .clone()) or use an explicit adapter")
        return hook

    # ---- execution
    def __call__(self, *args, **kwargs):
        for v in list(args) + list(kwargs.values()):
            if torch.is_tensor(v) and v.requires_grad:
                raise UnsupportedModel("inputs that require gradients are not supported: execution is inference-only")
        if not self._busy.acquire(blocking=False):
            raise UnsupportedModel("one attached model runs one forward at a time; use a separate session for a concurrent forward")
        try:
            with torch.inference_mode():
                out = self.module(*args, **kwargs)
            if not self.streaming and self._arena_ptr is not None and _aliases(out, {self._arena_ptr}):
                raise UnsupportedModel("the forward returned a view of the shared weights: an output must own its storage (a writable alias of the "
                                       "owner's memory would leave this session). Return a copy or use an explicit adapter")
            return out
        except (TypeError, AttributeError) as e:
            if self.streaming and "None" in str(e):
                raise UnsupportedModel(f"the forward used a weight outside the call of the submodule that owns it ({e}). With streamed units every weight "
                                       "must be read inside its unit's module call; this model needs an explicit adapter") from e
            raise
        finally:
            self._busy.release()

    forward = __call__

    def export_copy(self) -> dict[str, torch.Tensor]:
        """Detached private copies of the weights (resident modes): the explicit way to obtain a state dict."""
        if self.streaming:
            raise UnsupportedModel("a streaming session never holds the whole model; export from the checkpoint instead")
        w = self.client.resident()
        return {n: w[n].detach().clone() for n in self._bound}

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []
        for n in self._bound:
            self._place(n, None)


class ModuleAdapter(Adapter):
    executions = ("model",)

    def __init__(self, factory: Callable[[], nn.Module], unit_modules: dict[str, str] | None = None, buffer_init: Callable[[str], torch.Tensor] | None = None,
                 strict: bool = True, name: str = "module", shared_buffers=()):
        """factory: builds the private skeleton (any parameter values; they are replaced). Wrap construction in `empty_parameters()` to
        skip allocating them. unit_modules: {unit: module path} when a unit id is not itself the module path (streaming).
        buffer_init: name -> tensor for buffers the checkpoint does not store and the skeleton left unallocated.
        shared_buffers: names or glob patterns of stored buffers the caller declares immutable; they are bound to the shared memory.
        Every other stored buffer becomes a private copy in each worker (a forward may modify it)."""
        self.factory, self.unit_modules, self.buffer_init, self.strict = factory, unit_modules, buffer_init, strict
        self.shared_buffers = tuple(shared_buffers)
        self.id = f"{name}/1"

    def attach(self, client, execution: str, prefetch_depth: int) -> AttachedModule:
        return AttachedModule(self.factory(), client, self, prefetch_depth)


def module(factory: Callable[[], nn.Module], **kw) -> ModuleAdapter:
    return ModuleAdapter(factory, **kw)


def huggingface(config, model_class, **kw) -> ModuleAdapter:
    """A transformers model class built from its config without allocating parameters. Buffers the class creates in its constructor
    (position tables and the like) are created normally and stay private. Only the plain forward is covered: `generate()` and other
    helpers are not advertised."""
    def factory():
        with empty_parameters():
            return model_class(config)
    kw.setdefault("name", f"huggingface:{model_class.__name__}")
    return ModuleAdapter(factory, **kw)
