"""CoSelTune on one unpadded sequence, following Algorithm 1."""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .adapters import LoRA
from .attention import forward_attention, selected_attention
from .selection import Selection


def _heads(x, dim):
    return x.view(1, x.size(0), -1, dim).transpose(1, 2)


def _rotary(raw, norm, cos, sin):
    x = _heads(raw, cos.size(-1))
    if norm is not None:
        x = norm(x)
    left, right = x.chunk(2, -1)
    return x * cos[:, None] + torch.cat((-right, left), -1) * sin[:, None]


class _AtForwardValue(torch.autograd.Function):
    """Use the numerical forward values and the selected recomputation graph."""

    @staticmethod
    def forward(ctx, recomputed, numerical):
        return numerical

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def _query(layer, hidden, cos, sin):
    x = layer.input_layernorm(hidden)
    attn = layer.self_attn
    q = _rotary(attn.q_proj(x), getattr(attn, "q_norm", None), cos, sin)
    return x, q


def _ffn(layer, x):
    return x + layer.mlp(layer.post_attention_layernorm(x))


def _layer(layer, hidden, chosen, pos, d, n_prefix, scan_stop, rope, selected_rope,
           compress, symmetric):
    a = layer.self_attn
    n = hidden.size(0)
    # Only these rows have a graph continuing into the previous layer.
    selected_x, qs = checkpoint(_query, layer, chosen, *selected_rope, use_reentrant=False)
    with torch.no_grad():
        x, q = _query(layer, hidden, *rope)

    def project(projection):
        return projection.local(x, selected_x, pos, d, compress=compress, symmetric=symmetric)

    k_raw, v_raw = project(a.k_proj), project(a.v_proj)
    k = checkpoint(_rotary, k_raw, getattr(a, "k_norm", None), *rope, use_reentrant=False)
    v = _heads(v_raw, a.head_dim)
    with torch.no_grad():
        outputs, lse = forward_attention(q, k, v, a.scaling)
        residual = hidden + a.o_proj(outputs.transpose(1, 2).reshape(n, -1))
        # Do not retain full-length gate/up activations for the next layer.
        after = torch.empty_like(residual)
        for start in range(0, n, 1024):
            after[start:start + 1024] = _ffn(layer, residual[start:start + 1024])
        q_ref = q.index_select(2, pos)
        o_ref = outputs.index_select(2, pos)
        l_ref = lse.index_select(2, pos)

    qs = _AtForwardValue.apply(qs, q_ref)
    attn = selected_attention(qs, k, v, o_ref, l_ref, pos, n_prefix, scan_stop, a.scaling)
    mid = chosen + a.o_proj(attn.transpose(1, 2).reshape(len(pos), -1))
    mid = _AtForwardValue.apply(mid, residual.index_select(0, pos))
    out = checkpoint(_ffn, layer, mid, use_reentrant=False)
    return after, _AtForwardValue.apply(out, after.index_select(0, pos))


def selected_hidden(model, input_ids, prefix_length, mask: Selection, *, compress=True,
                    symmetric=False):
    """Return final hidden states in mask.positions order. No input truncation."""
    if input_ids.ndim != 1 or not 0 < prefix_length < len(input_ids):
        raise ValueError("Expected one 1-D sequence and a nonempty prefix and suffix")
    positions = mask.positions
    if (not positions or tuple(sorted(set(positions))) != positions
            or positions[0] < 0 or positions[-1] >= len(input_ids)
            or len(mask.prefix) != sum(p < prefix_length for p in positions)):
        raise ValueError("Invalid selection or mismatched prefix_length")
    backbone = model.model
    if not isinstance(backbone.layers[0].self_attn.q_proj, LoRA):
        raise ValueError("Call add_adapters(model) before training")
    pos = input_ids.new_tensor(positions)
    scan_stop = mask.prefix[-1] + 1 if mask.prefix else 0
    with torch.no_grad():
        hidden = backbone.embed_tokens(input_ids)
        chosen = hidden.index_select(0, pos)
        indices = torch.arange(len(input_ids), device=input_ids.device)[None]
        rope = backbone.rotary_emb(hidden[None], indices)
        selected_rope = tuple(r.index_select(1, pos) for r in rope)
    for layer in backbone.layers:
        hidden, chosen = _layer(
            layer, hidden, chosen, pos, prefix_length, len(mask.prefix), scan_stop,
            rope, selected_rope, compress, symmetric,
        )
    return backbone.norm(chosen)


def _ce(head, h, labels):
    return F.cross_entropy(head(h).float(), labels, reduction="sum")


def coseltune_loss(model, input_ids, labels, prefix_length, mask: Selection, *,
                   compress=True, symmetric=False, full_backward=False):
    """Mean cross-entropy on retained next-token labels.

    full_backward runs the dense Transformers backbone on the same targets.
    With all targets it gives the full LoRA warm-up and control objective.
    """
    if input_ids.shape != labels.shape or input_ids.ndim != 1 or not mask.targets:
        raise ValueError("Need matching 1-D inputs and labels with at least one target")
    target = input_ids.new_tensor(mask.targets)
    if mask.targets[0] < prefix_length or mask.targets[-1] >= len(labels) - 1:
        raise ValueError("Prediction indices must lie in the suffix and precede their labels")
    answers = labels.index_select(0, target + 1)
    if full_backward:
        dense = model.model(input_ids=input_ids[None], use_cache=False).last_hidden_state[0]
        states = dense.index_select(0, target)
    else:
        h = selected_hidden(model, input_ids, prefix_length, mask,
                            compress=compress, symmetric=symmetric)
        lookup = {p: i for i, p in enumerate(mask.positions)}
        states = h.index_select(0, input_ids.new_tensor([lookup[p] for p in mask.targets]))
    # Checkpoint each vocabulary block so only one block of logits is live at a time.
    total = sum(checkpoint(_ce, model.lm_head, x, y, use_reentrant=False)
                for x, y in zip(states.split(128), answers.split(128), strict=True))
    return total / len(mask.targets)
