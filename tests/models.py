"""Small models and checkpoints for the tests."""
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 2 * d)
        self.fc2 = nn.Linear(2 * d, d, bias=False)
        self.register_buffer("scale", torch.ones(1))               # stored in the checkpoint (immutable buffer)

    def forward(self, h):
        return h + self.fc2(torch.nn.functional.gelu(self.fc1(self.norm(h)))) * self.scale


class TinyLM(nn.Module):
    """Embedding tied to the output head, a few blocks, one private (non-persistent) buffer."""

    def __init__(self, vocab=37, d=16, layers=3):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList(Block(d) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.embed.weight
        self.register_buffer("calls", torch.zeros((), dtype=torch.long), persistent=False)

    def forward(self, ids):
        self.calls += 1                                            # mutable private state
        h = self.embed(ids)
        for layer in self.layers:
            h = layer(h)
        return self.head(self.norm(h))


class DirectAccess(TinyLM):
    """Reads a child's weight from the parent, outside that child's call: not coverable by module hooks."""

    def forward(self, ids):
        h = self.embed(ids)
        return h @ self.layers[0].fc2.weight.T[:, :h.shape[-1]].T if False else torch.nn.functional.linear(h, self.head.weight)


UNITS = ["embed", "layers.*", "norm", "head"]
TIES = [("embed.weight", "head.weight")]


def tiny_lm(seed=0, dtype=torch.float32, **kw):
    torch.manual_seed(seed)
    m = TinyLM(**kw).to(dtype).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def mixed_tensors(seed=0):
    """A checkpoint with several dtypes, a scalar, an integer and a boolean buffer, an empty tensor and a tie held in one storage."""
    g = torch.Generator().manual_seed(seed)
    emb = torch.randn(50, 16, generator=g).to(torch.bfloat16)
    t = {"emb.weight": emb, "head.weight": emb, "head.norm": torch.randn(16, generator=g), "head.steps": torch.tensor(7, dtype=torch.int64),
         "head.mask": torch.tensor([True, False, True]), "head.empty": torch.zeros(0, 3)}
    for i in range(4):
        t[f"layers.{i}.w"] = torch.randn(16, 16, generator=g).half()
        t[f"layers.{i}.b"] = torch.randn(16, generator=g)
    return t


MIXED_UNITS = ["emb", "layers.*", "head"]


def tiny_bamba(dtype=torch.float16, seed=20261128):
    """A random five-layer Bamba (transformers), every block made to matter, 'stored' in half precision. -> (module, config)"""
    from transformers import BambaConfig, BambaForCausalLM
    cfg = BambaConfig(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2,
                      attn_layer_indices=[1, 3], mamba_n_heads=8, mamba_d_head=16, mamba_d_state=16, mamba_chunk_size=64, max_position_embeddings=4096)
    torch.manual_seed(seed)
    m = BambaForCausalLM(cfg)
    with torch.no_grad():
        for lyr in m.model.layers:
            (lyr.mamba.out_proj if lyr.block_type == "linear_attention" else lyr.self_attn.o_proj).weight.mul_(40.0)
            if lyr.block_type == "linear_attention":
                lyr.mamba.dt_bias.add_(torch.linspace(-4.0, 1.0, lyr.mamba.dt_bias.numel()))
                lyr.mamba.D.mul_(0.05)
    m = m.to(dtype).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, cfg


def big_tensors(layers=6, dim=768, seed=0):
    """Units of a few megabytes: every matrix is split between the owners by the per-parameter layout."""
    g = torch.Generator().manual_seed(seed)
    t = {}
    for i in range(layers):
        t[f"layers.{i}.w"] = torch.randn(dim, dim, generator=g).half()
        t[f"layers.{i}.b"] = torch.randn(dim, generator=g)
    return t


def stall(stream, n, device=None):
    """Enqueue n large matrix products on a CUDA stream: slow device work that later work on the stream must follow."""
    with torch.cuda.stream(stream):
        a = torch.randn(3072, 3072, device=device if device is not None else stream.device)
        for _ in range(n):
            a = (a @ a).clamp_(-1.0, 1.0)
    return a
