"""Causal grouped-query attention with separate prefix and suffix backward scans."""

import torch
from torch.autograd.function import once_differentiable


@torch.no_grad()
def forward_attention(q, k, v, scale):
    """Full numerical attention. CUDA FlashAttention also returns log-normalizers."""
    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        out, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            q.contiguous(), k.contiguous(), v.contiguous(), 0.0, is_causal=True, scale=scale
        )
        return out, lse[..., :q.size(2)]
    # CPU / FP32 reference. Only materialize a short strip of query rows.
    h, n, dim = q.shape[1:]
    kv_heads = k.size(1)
    groups = h // kv_heads
    out, lse = [], []
    for start in range(0, n, 256):
        stop = min(n, start + 256)
        width = stop - start
        query = q[0, :, start:stop].reshape(kv_heads, groups * width, dim)
        scores = (query @ k[0, :, :stop].transpose(1, 2)) * scale
        scores = scores.view(h, width, stop)
        mask = torch.ones(width, stop, dtype=torch.bool, device=q.device).triu(start + 1)
        scores.masked_fill_(mask, -torch.inf)
        lse.append(scores.logsumexp(-1))
        prob = scores.softmax(-1).view(kv_heads, groups * width, stop)
        out.append((prob @ v[0, :, :stop]).view(h, width, dim))
    return torch.cat(out, 1)[None], torch.cat(lse, 1)[None]


@torch.no_grad()
def selected_attention_vjp(q, k, v, output, lse, positions, incoming,
                           *, scale, visible_keys, query_block, key_block):
    """O(C*T) full dQ/dK/dV for C real causal query positions, shared GQA.

    Full K/V adjoints are temporary per-layer buffers; no full hidden adjoint
    is formed. FP32 accumulation is explicitly distinct from Flash BF16 VJP.
    """
    hq, count, dimension = q.shape
    hkv, total, _ = k.shape
    if hq % hkv or v.shape != k.shape or not 0 < visible_keys <= total:
        raise ValueError('Invalid selected attention geometry')
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    groups = hq // hkv
    with torch.autocast(device_type=q.device.type, enabled=False):
        dq = torch.zeros_like(q, dtype=dtype)
        dk, dv = (torch.zeros_like(k, dtype=dtype) for _ in range(2))
        for first in range(0, count, query_block):
            last = min(first + query_block, count)
            width = last - first
            Q = q[:, first:last].to(dtype).reshape(hkv, groups*width, dimension)
            D = incoming[:, first:last].to(dtype).reshape(hkv, groups*width, dimension)
            O = output[:, first:last].to(dtype).reshape_as(Q)
            L = lse[:, first:last].to(dtype).reshape(hkv, groups*width, 1)
            center = (D*O).sum(-1, keepdim=True)
            query_positions = positions[first:last].repeat(groups)[None, :, None]
            dQ = torch.zeros_like(Q)
            for left in range(0, visible_keys, key_block):
                right = min(left + key_block, visible_keys)
                K, V = (x[:, left:right].to(dtype) for x in (k, v))
                p = torch.bmm(Q, K.transpose(1, 2)).mul_(scale).sub_(L)
                key_positions = torch.arange(left, right, device=q.device)[None, None, :]
                p.masked_fill_(key_positions > query_positions, -torch.inf).exp_()
                score = torch.bmm(D, V.transpose(1, 2)).sub_(center).mul_(p)
                dQ.baddbmm_(score, K, alpha=scale)
                dk[:, left:right].baddbmm_(score.transpose(1, 2), Q, alpha=scale)
                dv[:, left:right].baddbmm_(p.transpose(1, 2), D)
            dq[:, first:last] = dQ.reshape(hq, width, dimension)
    return dq, dk, dv

class SelectedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, original_output, original_lse,
                positions, scale, visible_keys, query_block, key_block):
        ctx.save_for_backward(query, key, value, original_output, original_lse, positions)
        ctx.scale, ctx.visible_keys = float(scale), int(visible_keys)
        ctx.query_block, ctx.key_block = int(query_block), int(key_block)
        return original_output

    @staticmethod
    @once_differentiable
    def backward(ctx, incoming):
        q, k, v, o, l, positions = ctx.saved_tensors
        gradients = selected_attention_vjp(q[0], k[0], v[0], o[0], l[0], positions,
            incoming[0], scale=ctx.scale, visible_keys=ctx.visible_keys,
            query_block=ctx.query_block, key_block=ctx.key_block)
        return (*(g[None].to(x.dtype) for g, x in zip(gradients, (q, k, v))),
                None, None, None, None, None, None, None)


def selected_attention(q, k, v, output, lse, positions, prefix_count, prefix_stop, scale):
    """Keep true sequence positions for causal masking, including sparse queries."""
    pieces = []
    count = positions.numel()
    for start, end, limit in ((0, prefix_count, prefix_stop), (prefix_count, count, k.size(2))):
        if end > start:
            pieces.append(SelectedAttention.apply(
                q[:, :, start:end], k, v, output[:, :, start:end], lse[:, :, start:end],
                positions[start:end], scale, limit, 64, 2048,
            ))
    return torch.cat(pieces, dim=2)
