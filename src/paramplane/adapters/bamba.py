"""Explicit stepping forward for Bamba checkpoints (transformers `BambaForCausalLM`): execution="fp32_reference".

An explicit custom-forward adapter (DESIGN.md §6, §7), migrated from the research harness this package came from. The forward is
written here from the checkpoint's tensors:

  * weight matrices stay in the checkpoint's stored dtype (fp16 for Bamba-9B-v2) and are upcast to fp32 where they are used; every
    activation, state and small parameter is fp32. An upcast from half precision is exact, so this is the arithmetic of an fp32 load;
  * a stream is consumed in blocks of tokens with carried, private state: convolution tail and SSM state per Mamba block, keys and
    values per attention block;
  * each Mamba block's scan is one call `outer.scan(x, dt, A, B, C, init)` with the step size as an argument, so a controller can wrap
    the model (an object with `embed` and `scan` that forwards to `_inner`) and decide the step size. The position rule of the
    attention blocks (native RoPE, or YaRN) is an argument of each stepper. Controllers, position rules and states are private to a
    worker; only the weights are shared.

Units: "embed", "layer.<i>" for every layer (its norms, mixer and MLP), "head" (final norm and output projection). With a streaming
cohort each unit is leased for the time it is used and the next one is prefetched.
Derived values (-exp(A_log) and the fp32 copies of small parameters) are computed privately at each use; nothing derived is shared.
Needs `mamba_ssm` (the Triton scan kernel) and `transformers` (the configuration and its rotary frequencies).
"""
from __future__ import annotations

import copy
import os

import torch
import torch.nn.functional as F

from ..errors import BackendUnavailable, UnsupportedModel
from .base import Adapter


def f32(w: torch.Tensor) -> torch.Tensor:
    return w if w.dtype == torch.float32 else w.float()


class Rope:
    """Rotary position rule: inverse frequencies over the first 2·n_freq head dimensions and a factor on the rotated query and key parts."""

    def __init__(self, inv_freq, factor: float = 1.0):
        self.inv_freq = torch.as_tensor(inv_freq).double()
        self.factor = float(factor)

    def cos_sin(self, pos: torch.Tensor, device):
        fr = pos.double()[:, None] * self.inv_freq.to(device)[None]
        emb = torch.cat([fr, fr], -1)
        return (emb.cos() * self.factor).float(), (emb.sin() * self.factor).float()

    @staticmethod
    def apply(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        rot = cos.shape[-1]
        a, rest = t[..., :rot], t[..., rot:]
        h1, h2 = a[..., :rot // 2], a[..., rot // 2:]
        return torch.cat([a * cos[None, None] + torch.cat([-h2, h1], -1) * sin[None, None], rest], -1)


class BambaStepping(Adapter):
    id = "bamba_stepping/1"
    executions = ("fp32_reference",)

    def __init__(self, config):
        self.config = config
        if config.hidden_act not in ("silu", "swish"):
            raise UnsupportedModel(f"hidden_act {config.hidden_act!r} is not covered by this adapter")
        if config.mamba_n_groups != 1:
            raise UnsupportedModel("this adapter covers one group of B and C per Mamba block")
        for flag, want in (("attention_bias", False), ("mlp_bias", False), ("mamba_proj_bias", False), ("mamba_conv_bias", True)):
            if bool(getattr(config, flag, want)) != want:            # the forward below has no term for these biases: refuse, do not drop them
                raise UnsupportedModel(f"{flag}={getattr(config, flag)} is not covered by this adapter (it implements {flag}={want})")

    def units(self, names: list[str]) -> dict[str, list[str]]:
        """Unit definitions for Service.from_checkpoint(units=adapter.units)."""
        cfg = self.config
        units = {"embed": ["model.embed_tokens.weight"]}
        for i in range(cfg.num_hidden_layers):
            units[f"layer.{i}"] = [n for n in names if n.startswith(f"model.layers.{i}.")]
        units["head"] = ["model.final_layernorm.weight", "lm_head.weight"]
        covered = {n for v in units.values() for n in v}
        if covered != set(names):
            raise UnsupportedModel(f"checkpoint tensors outside the Bamba layout: {sorted(set(names) ^ covered)[:4]}")
        return units

    def attach(self, client, execution: str, prefetch_depth: int) -> "BambaModel":
        os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")              # exact fp32 in Triton kernels; recorded in the session's numeric settings.
        try:                                                             # (It only takes effect if Triton has not been loaded yet: set it in the environment to be sure.)
            from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined  # noqa: F401
        except Exception as e:
            raise BackendUnavailable(f"the Bamba stepping adapter needs mamba_ssm's Triton scan kernel: {e}") from e
        return BambaModel(self.config, client, prefetch_depth)


class BambaModel:
    """The checkpoint as a stepping model. Attributes for controllers: n_layers (Mamba blocks), H, P, N, G, V, device, dtype."""

    def __init__(self, config, client, prefetch_depth: int):
        from transformers.models.bamba.modeling_bamba import BambaRotaryEmbedding
        self.config, self.client, self.prefetch_depth = config, client, prefetch_depth
        self.device = client.backend.torch_device(client.device)
        self.dtype, self.V, self.G = torch.float32, int(config.vocab_size), 1
        self.H, self.P, self.N = int(config.mamba_n_heads), int(config.mamba_d_head), int(config.mamba_d_state)
        self.d = int(config.mamba_expand * config.hidden_size)
        if self.d != self.H * self.P:
            raise UnsupportedModel("mamba_expand * hidden_size must equal mamba_n_heads * mamba_d_head")
        self.kinds = ["attn" if i in set(config.attn_layer_indices or []) else "mamba" for i in range(config.num_hidden_layers)]
        self.mamba_layers = [i for i, k in enumerate(self.kinds) if k == "mamba"]
        self.attn_layers = [i for i, k in enumerate(self.kinds) if k == "attn"]
        self.n_layers = len(self.mamba_layers)
        self.eps = float(config.rms_norm_eps)
        self.dt_limit = tuple(float(v) for v in config.time_step_limit)
        self.heads, self.kv = int(config.num_attention_heads), int(config.num_key_value_heads)
        self.hd = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
        rot = BambaRotaryEmbedding(config)
        self.native_rope = Rope(rot.inv_freq.detach().cpu(), float(rot.attention_scaling))
        need = set(client.manifest.units)
        want = {"embed", "head"} | {f"layer.{i}" for i in range(config.num_hidden_layers)}
        if need != want:
            raise UnsupportedModel("the cohort's units are not this adapter's (start the service with units=adapters.bamba_stepping(config).units)")
        self._li = 0

    def close(self) -> None:
        """Nothing is bound between calls: weights are taken from the session inside each block."""
        return None

    # ---- position rules (private objects)
    def yarn(self, factor: float, original_len: int) -> Rope:
        """YaRN as the transformers library computes it for this configuration (beta_fast 32, beta_slow 1, attention factor
        0.1 ln(factor) + 1 on the rotated parts). The configuration is not modified."""
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
        cfg = copy.deepcopy(self.config)
        base = dict(cfg.rope_parameters)
        cfg.rope_parameters = {"rope_type": "yarn", "rope_theta": base["rope_theta"], "partial_rotary_factor": base.get("partial_rotary_factor", 1.0),
                               "factor": float(factor), "original_max_position_embeddings": int(original_len)}
        inv, att = ROPE_INIT_FUNCTIONS["yarn"](cfg, "cpu")
        return Rope(inv.detach().cpu(), float(att))

    # ---- the interface a controller wraps
    def embed(self, ids) -> torch.Tensor:
        self._li = 0
        with self.client.use("embed") as w:
            return F.embedding(torch.as_tensor(ids, dtype=torch.long, device=self.device)[None], w["model.embed_tokens.weight"]).float()

    def scan(self, x, dt, A, B, C, init):
        """x [1, k, H, P], dt [1, k, H], A [H], B / C [1, k, N], init [1, H, P, N] -> (y, final state)."""
        from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
        self._li += 1
        with torch.cuda.device(x.device):                                # Triton launches on the current CUDA device: make it the worker's
            return mamba_chunk_scan_combined(x.contiguous(), dt.contiguous(), A, B[:, :, None].contiguous(), C[:, :, None].contiguous(),
                                             int(self.config.mamba_chunk_size), D=None, initial_states=init, return_final_states=True)

    @staticmethod
    def rms(h, w, eps):
        return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * w

    def stepper(self, outer=None, block: int = 64, rope: Rope | None = None) -> "Stepper":
        """A new stream. outer: this model or a controller wrapping it; rope: the attention position rule (default: the native one)."""
        return Stepper(self, outer or self, block, rope)

    def generate(self, ids, eos: int | None, max_new: int = 128, block: int = 64, rope: Rope | None = None, outer=None) -> dict:
        """Prefill, then greedy decoding: every chosen token is consumed once; stops after `eos` or max_new tokens."""
        with torch.inference_mode():
            st = self.stepper(outer, block, rope)
            lg = st.consume(ids, "last")
            out, stop = [], "cap"
            while True:
                tok = int(torch.argmax(lg))
                out.append(tok)
                lg = st.consume([tok], "last")
                if eos is not None and tok == eos:
                    stop = "stop"
                    break
                if len(out) >= max_new:
                    break
        return {"ids": out, "stop": stop, "consumed": st.pos}


class Stepper:
    """One continuing stream with private state. consume(ids, want): want None | 'last' | 'all' -> logits."""

    def __init__(self, model: BambaModel, outer, block: int, rope: Rope | None):
        m = self.m = model
        self.outer, self.block, self.pos = outer, int(block), 0
        self.rope = rope or m.native_rope
        dev = m.device
        self.states = {i: torch.zeros(1, m.H, m.P, m.N, dtype=torch.float32, device=dev) for i in m.mamba_layers}
        self.tails = {i: torch.zeros(1, int(m.config.mamba_d_conv) - 1, m.d + 2 * m.N, dtype=torch.float32, device=dev) for i in m.mamba_layers}
        self.kv = {i: None for i in m.attn_layers}
        self.last_logits = None

    def consume(self, ids, want: str | None = None):
        out = []
        # fp32_reference means fp32 arithmetic whatever the caller's context: an ambient autocast would run these operations in half precision
        with torch.inference_mode(), torch.autocast(device_type=self.m.device.type, enabled=False):
            for a in range(0, len(ids), self.block):
                lg = self._block(ids[a:a + self.block], want)
                if want == "all":
                    out.append(lg)
        return torch.cat(out) if want == "all" else self.last_logits if want == "last" else None

    def _block(self, ids, want):
        m, client = self.m, self.m.client
        k = len(ids)
        h = self.outer.embed(ids).float()
        pos = torch.arange(self.pos, self.pos + k, device=m.device)
        n = len(m.kinds)
        for i, kind in enumerate(m.kinds):
            with client.use(f"layer.{i}") as w:
                if m.prefetch_depth:
                    client.prefetch(f"layer.{i + 1}" if i + 1 < n else "head" if want is not None else "embed")
                p = f"model.layers.{i}."
                u = m.rms(h, w[p + "input_layernorm.weight"].float(), m.eps)
                h = h + (self._mamba(i, w, p + "mamba.", u) if kind == "mamba" else self._attn(i, w, p + "self_attn.", u, pos))
                u = m.rms(h, w[p + "pre_ff_layernorm.weight"].float(), m.eps)
                ff = p + "feed_forward."
                h = h + F.linear(F.silu(F.linear(u, f32(w[ff + "gate_proj.weight"]))) * F.linear(u, f32(w[ff + "up_proj.weight"])), f32(w[ff + "down_proj.weight"]))
        self.pos += k
        if want is None:
            return None
        with client.use("head") as w:
            hh = h[0] if want == "all" else h[0, -1:]
            lg = F.linear(m.rms(hh, w["model.final_layernorm.weight"].float(), m.eps), f32(w["lm_head.weight"]))
        self.last_logits = lg[-1]
        return lg

    def _mamba(self, i, w, p, u):
        m = self.m
        k, d, H, P, N = u.shape[1], m.d, m.H, m.P, m.N
        proj = F.linear(u, f32(w[p + "in_proj.weight"]))
        z, xBC, dtr = proj[..., :d], proj[..., d:2 * d + 2 * N], proj[..., -H:]
        pre = torch.cat([self.tails[i], xBC], 1)
        self.tails[i] = pre[:, -(int(m.config.mamba_d_conv) - 1):]
        conv_w = w[p + "conv1d.weight"].float()
        xBC = F.silu(F.conv1d(pre.transpose(1, 2), conv_w, w[p + "conv1d.bias"].float(), groups=conv_w.shape[0]).transpose(1, 2))   # no padding: the carried tail is the left context
        x = xBC[..., :d].reshape(1, k, H, P)
        Bm, Cm = xBC[..., d:d + N], xBC[..., d + N:]
        dt = F.softplus(dtr + w[p + "dt_bias"].float()).clamp(*m.dt_limit)
        A = -torch.exp(w[p + "A_log"].float())                           # derived privately at each use
        y, S = self.outer.scan(x, dt, A, Bm, Cm, self.states[i])
        self.states[i] = S
        v = (y + x * w[p + "D"].float()[None, None, :, None]).reshape(1, k, d) * F.silu(z)    # skip on x, gate, then the norm
        v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + m.eps) * w[p + "norm.weight"].float()
        return F.linear(v, f32(w[p + "out_proj.weight"]))

    def _attn(self, i, w, p, u, pos):
        m = self.m
        k, nh, nkv, hd = u.shape[1], m.heads, m.kv, m.hd
        rep, T0 = nh // nkv, self.pos
        q = F.linear(u, f32(w[p + "q_proj.weight"])).reshape(1, k, nh, hd).transpose(1, 2)
        kk = F.linear(u, f32(w[p + "k_proj.weight"])).reshape(1, k, nkv, hd).transpose(1, 2)
        vv = F.linear(u, f32(w[p + "v_proj.weight"])).reshape(1, k, nkv, hd).transpose(1, 2)
        cos, sin = self.rope.cos_sin(pos, u.device)
        q, kk = self.rope.apply(q, cos, sin), self.rope.apply(kk, cos, sin)
        st = self.kv[i]
        if st is None or T0 + k > st[0].shape[2]:                       # the key / value store grows geometrically
            cap = max(4096, 2 * (T0 + k))
            K = torch.empty(1, nkv, cap, hd, dtype=torch.float32, device=u.device)
            V = torch.empty_like(K)
            if st is not None:
                K[:, :, :T0], V[:, :, :T0] = st[0][:, :, :T0], st[1][:, :, :T0]
            st = self.kv[i] = (K, V)
        st[0][:, :, T0:T0 + k], st[1][:, :, T0:T0 + k] = kk, vv
        T = T0 + k
        mask = (torch.arange(T, device=u.device)[None] <= pos[:, None]).repeat(rep, 1)        # causal inside the block
        o = F.scaled_dot_product_attention(q.reshape(1, nkv, rep * k, hd), st[0][:, :, :T], st[1][:, :, :T], attn_mask=mask)
        return F.linear(o.reshape(1, nh, k, hd).transpose(1, 2).reshape(1, k, nh * hd), f32(w[p + "o_proj.weight"]))
