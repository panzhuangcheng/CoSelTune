"""Q/K/V LoRA and the local parameter gradient in Section 3.3."""

import math

import torch
from torch import nn
from torch.autograd.function import once_differentiable


class LoRA(nn.Module):
    """Frozen base projection with FP32 master factors and no dropout."""

    def __init__(self, base, rank, scale, seed):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = scale
        generator = torch.Generator(device="cpu").manual_seed(seed)
        limit = 1 / math.sqrt(base.in_features)
        a = torch.empty(rank, base.in_features, dtype=torch.float32, device="cpu")
        a.uniform_(-limit, limit, generator=generator)
        self.A = nn.Parameter(a.to(base.weight.device))
        self.B = nn.Parameter(self.A.new_zeros(base.out_features, rank))

    def forward(self, x):
        return self.base(x) + self.scale * ((x @ self.A.to(x).T) @ self.B.to(x).T)

    def local(self, x, selected_x, positions, cut, *, compress, symmetric):
        return _LocalKV.apply(
            x, selected_x, self.A, self.B, self.base, self.scale, positions, cut, compress, symmetric
        )


def add_adapters(model, *, rank=4, scale=2.0, seed=961800):
    """Modify a dense, full-attention Qwen3 or Llama causal LM in place."""
    if model.config.model_type not in {"qwen3", "llama"}:
        raise ValueError("Only dense Qwen3 and Llama backbones are supported")
    if rank <= 0 or model.config.attention_dropout != 0:
        raise ValueError("Use a positive rank and zero attention dropout")
    for layer in model.model.layers:
        if isinstance(layer.self_attn.q_proj, LoRA):
            raise ValueError("Adapters already installed")
        if getattr(layer.self_attn, "sliding_window", None):
            raise ValueError("Sliding-window attention is unsupported")
    model.requires_grad_(False)
    model.config.use_cache = False
    for i, layer in enumerate(model.model.layers):
        for j, name in enumerate(("q_proj", "k_proj", "v_proj")):
            base = getattr(layer.self_attn, name)
            setattr(layer.self_attn, name, LoRA(base, rank, scale, seed + 3 * i + j))
    return model


def trainable(model):
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def _care(z, x):
    """M = (Z^T Z + 1e-6 I)^(-1) Z^T X. Avoid a full FP32 copy of X."""
    z = z.float()
    gram = z.T @ z
    gram.diagonal().add_(1e-6)
    rhs = z.new_zeros(z.size(1), x.size(1))
    for i in range(0, len(x), 4096):
        rhs.addmm_(z[i:i + 4096].T, x[i:i + 4096].float())
    return torch.linalg.solve(gram, rhs)


class _LocalKV(torch.autograd.Function):
    """All rows train A/B. Only selected rows return a gradient to the input.

    x is the detached full normalized input. selected_x carries the cross-layer
    autograd graph for positions only. The suffix keeps exact projection inputs.
    """

    @staticmethod
    def forward(ctx, x, selected_x, a, b, base, scale, positions, cut, compress, symmetric):
        if x.requires_grad or selected_x.size(0) != positions.numel():
            raise ValueError("Expected a detached full input and one selected row per position")
        z = x @ a.to(x).T
        value = base(x) + scale * (z @ b.to(x).T)
        if compress:
            prefix = _care(z[:cut], x[:cut])
            # A slice alone would pin the storage for all prefix rows.
            suffix = x[cut:].clone()
        else:
            prefix, suffix = x[:cut], x[cut:]
        ctx.save_for_backward(a, b, z, prefix, suffix, positions, base.weight)
        ctx.scale, ctx.cut = scale, cut
        ctx.compress, ctx.symmetric = compress, symmetric
        return value

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        a, b, z, prefix, suffix, pos, weight = ctx.saved_tensors
        selected = grad.index_select(0, pos)
        if ctx.symmetric:
            grad = torch.zeros_like(grad).index_copy_(0, pos, selected)
        if getattr(weight, "quant_state", None) is not None:
            from bitsandbytes.functional import dequantize_4bit
            weight = dequantize_4bit(weight.data, weight.quant_state)
        dx = selected @ weight.to(selected) + ((ctx.scale * selected) @ b.to(selected)) @ a.to(selected)
        g = grad.float() * ctx.scale
        db = g.T @ z.float()
        dz = g @ b.float()
        d = ctx.cut
        if ctx.compress:
            da = (dz[:d].T @ z[:d].float()) @ prefix
        else:
            da = dz[:d].T @ prefix.float()
        da.addmm_(dz[d:].T, suffix.float())
        return None, dx, da, db, None, None, None, None, None, None
