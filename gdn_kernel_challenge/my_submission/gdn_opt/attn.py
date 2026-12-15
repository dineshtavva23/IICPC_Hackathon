"""Causal grouped-query attention for prefill, as blocked cuBLAS matmuls.

On sm_75 PyTorch's SDPA has no flash kernel for head_dim 256 and falls back to the memory-efficient (cutlass) kernel,
which is slow at long prompts. Here each block of BLOCK query positions does
    scores = (q / sqrt(d)) k^T     over keys 0..end of the block only (causal: later keys are skipped, not masked)
    scores[last square] = -inf above the diagonal
    o = softmax(scores) v
as two tensor-core matmuls and one softmax (fp32 internally, fp16 out). The query heads of a KV group share a batch
entry, so K and V are never repeated per query head in memory. Scaling q by 1/sqrt(256) = 1/16 is exact in fp16.
"""
import torch

BLOCK = 1024


def causal_attention(q, k, v, scale, block=None):
    """q [B, Hq, T, D], k/v [B, Hk, T, D] (Hq a multiple of Hk) -> o [B, Hq, T, D]; query head h uses KV head h // rep."""
    B, Hq, T, D = q.shape
    Hk = k.shape[1]
    rep = Hq // Hk
    blk = block or BLOCK
    q5 = (q * scale).view(B, Hk, rep, T, D)
    out = torch.empty(B, Hk, rep, T, D, dtype=q.dtype, device=q.device)
    kt = k.transpose(-1, -2)[:, :, None]                       # [B, Hk, 1, D, T]
    v5 = v[:, :, None]                                         # [B, Hk, 1, T, D]
    for s in range(0, T, blk):
        e = min(T, s + blk)
        sc = torch.matmul(q5[:, :, :, s:e], kt[..., :e])       # [B, Hk, rep, L, e]
        L = e - s
        tri = torch.ones(L, L, dtype=torch.bool, device=q.device).triu_(1)
        sc[..., s:e].masked_fill_(tri, float("-inf"))
        out[:, :, :, s:e] = torch.matmul(torch.softmax(sc, dim=-1), v5[:, :, :, :e])
    return out.view(B, Hq, T, D)
