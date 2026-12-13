"""Causal prefill attention (flash-attention style) in Triton, with grouped-query heads read in place.

One program owns BM query rows of one (sequence, query head) and streams the key/value blocks of its KV head
(h // REP) through an online softmax (running max m, running sum l, unnormalised accumulator acc):
    s = q k^T * scale            (fp16/bf16 tensor-core dot, fp32 accumulate)
    m' = max(m, rowmax(s)),  p = exp2(s - m'),  acc = acc * exp2(m - m') + p v,  l = l * exp2(m - m') + rowsum(p)
Blocks strictly below the diagonal need no mask; the diagonal block masks key > query. The KV cache is never copied
per query head (no repeat_interleave), and the output is written directly in [B, T, H, D] so the o_proj input is a
free reshape. Follows the FlashAttention-2 forward algorithm (Dao, 2023) and Triton's fused-attention tutorial.
"""
import torch
import triton
import triton.language as tl

BM = 64
BN = 32
WARPS = 8
STAGES = 1


@triton.jit
def _update(q, k, v, m_i, l_i, acc, qk_scale, mask, MASKED: tl.constexpr):
    s = tl.dot(q, k) * qk_scale                                   # [BM, BN] in log2 units
    if MASKED:
        s = tl.where(mask, s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    p = tl.math.exp2(s - m_new[:, None])
    alpha = tl.math.exp2(m_i - m_new)
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return m_new, l_i, acc


@triton.jit
def _attn_fwd(q_ptr, k_ptr, v_ptr, o_ptr, T, qk_scale,
              sqb, sqh, sqt, skb, skh, skt, svb, svh, svt, sob, sot, soh,
              H: tl.constexpr, REP: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    mb = tl.program_id(0)
    bh = tl.program_id(1)
    b = (bh // H).to(tl.int64)
    h = bh % H
    kh = h // REP
    rm = mb * BM + tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rd = tl.arange(0, D)
    q = tl.load(q_ptr + b * sqb + h * sqh + rm[:, None] * sqt + rd[None, :], mask=rm[:, None] < T, other=0.0)
    kb = k_ptr + b * skb + kh * skh
    vb = v_ptr + b * svb + kh * svh
    m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, D], dtype=tl.float32)
    lo = mb * BM                                                  # keys [0, lo) are all visible: no mask
    for n in range(0, lo, BN):
        k = tl.load(kb + (n + rn)[None, :] * skt + rd[:, None])   # [D, BN]
        v = tl.load(vb + (n + rn)[:, None] * svt + rd[None, :])   # [BN, D]
        m_i, l_i, acc = _update(q, k, v, m_i, l_i, acc, qk_scale, None, False)
    for n in range(lo, lo + BM, BN):                              # diagonal block: key <= query
        kn = n + rn
        k = tl.load(kb + kn[None, :] * skt + rd[:, None], mask=kn[None, :] < T, other=0.0)
        v = tl.load(vb + kn[:, None] * svt + rd[None, :], mask=kn[:, None] < T, other=0.0)
        m_i, l_i, acc = _update(q, k, v, m_i, l_i, acc, qk_scale, kn[None, :] <= rm[:, None], True)
    acc = acc / l_i[:, None]
    tl.store(o_ptr + b * sob + rm[:, None] * sot + h * soh + rd[None, :], acc.to(o_ptr.dtype.element_ty),
             mask=rm[:, None] < T)


def causal_attention(q, k, v, scale, bm=BM, bn=BN, warps=WARPS, stages=STAGES, info=None):
    """q: [B, H, T, D]; k, v: [B, KVH, T, D] (any strides with a unit last dim). Returns o: [B, T, H, D]."""
    B, H, T, D = q.shape
    KVH = k.shape[1]
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
    o = torch.empty(B, T, H, D, dtype=q.dtype, device=q.device)
    kern = _attn_fwd[(triton.cdiv(T, bm), B * H)](
        q, k, v, o, T, scale * 1.4426950408889634,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), o.stride(0), o.stride(1), o.stride(2),
        H=H, REP=H // KVH, D=D, BM=bm, BN=bn, num_warps=warps, num_stages=stages)
    if info is not None:
        info["regs"], info["spills"] = kern.n_regs, kern.n_spills
    return o
