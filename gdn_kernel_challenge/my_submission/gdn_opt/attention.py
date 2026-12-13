"""Causal prefill attention (flash-attention style) in Triton, with grouped-query heads read in place.

One program owns BM query rows of one (sequence, query head) and streams the key/value blocks of its KV head
(h // REP) through an online softmax (running max m, running sum l, unnormalised accumulator acc):
    s = q k^T * scale            (fp16/bf16 tensor-core dot, fp32 accumulate)
    m' = max(m, rowmax(s)),  p = exp2(s - m'),  acc = acc * exp2(m - m') + p v,  l = l * exp2(m - m') + rowsum(p)
Blocks strictly below the diagonal need no mask; the diagonal block masks key > query. With head_dim 256 a whole q
or k tile does not fit a T4's registers / 64 KB shared memory, so s is accumulated over BD-wide head-dim slices
(q reloaded from L1/L2 per key block) and each program produces only a DV-wide slice of the output. The KV cache is never copied
per query head (no repeat_interleave), and the output is written directly in [B, T, H, D] so the o_proj input is a
free reshape. Follows the FlashAttention-2 forward algorithm (Dao, 2023) and Triton's fused-attention tutorial.
"""
import torch
import triton
import triton.language as tl

BM = 64
BN = 32
BD = 64          # QK^T is accumulated over head-dim slices of this width (q and k are never fully in registers)
DV = 128         # output head-dim slice per program (D // DV programs per query block recompute s)
WARPS = 4
STAGES = 1


@triton.jit
def _scores(qb, kb, rm, kn, T, sqt, skt, D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
            MASKED: tl.constexpr):
    s = tl.zeros([BM, BN], dtype=tl.float32)
    for c in tl.static_range(D // BD):
        rd = c * BD + tl.arange(0, BD)
        q = tl.load(qb + rm[:, None] * sqt + rd[None, :], mask=rm[:, None] < T, other=0.0)
        if MASKED:
            k = tl.load(kb + kn[None, :] * skt + rd[:, None], mask=kn[None, :] < T, other=0.0)
        else:
            k = tl.load(kb + kn[None, :] * skt + rd[:, None])
        s += tl.dot(q, k)
    return s


@triton.jit
def _attn_fwd(q_ptr, k_ptr, v_ptr, o_ptr, T, qk_scale,
              sqb, sqh, sqt, skb, skh, skt, svb, svh, svt, sob, sot, soh,
              H: tl.constexpr, REP: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
              BD: tl.constexpr, DV: tl.constexpr):
    mb = tl.program_id(0)
    bh = tl.program_id(1)
    pv = tl.program_id(2)
    b = (bh // H).to(tl.int64)
    h = bh % H
    kh = h // REP
    rm = mb * BM + tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rv = pv * DV + tl.arange(0, DV)
    qb = q_ptr + b * sqb + h * sqh
    kb = k_ptr + b * skb + kh * skh
    vb = v_ptr + b * svb + kh * svh
    m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, DV], dtype=tl.float32)
    lo = mb * BM                                                  # keys [0, lo) are all visible: no mask
    for n in range(0, lo + BM, BN):
        kn = n + rn
        if n < lo:
            s = _scores(qb, kb, rm, kn, T, sqt, skt, D, BD, BM, BN, False) * qk_scale
            v = tl.load(vb + kn[:, None] * svt + rv[None, :])
        else:                                                     # diagonal block: key <= query
            s = _scores(qb, kb, rm, kn, T, sqt, skt, D, BD, BM, BN, True) * qk_scale
            s = tl.where(kn[None, :] <= rm[:, None], s, float("-inf"))
            v = tl.load(vb + kn[:, None] * svt + rv[None, :], mask=kn[:, None] < T, other=0.0)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.math.exp2(s - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    tl.store(o_ptr + b * sob + rm[:, None] * sot + h * soh + rv[None, :], acc.to(o_ptr.dtype.element_ty),
             mask=rm[:, None] < T)


def causal_attention(q, k, v, scale, bm=BM, bn=BN, bd=BD, dv=DV, warps=WARPS, stages=STAGES, info=None):
    """q: [B, H, T, D]; k, v: [B, KVH, T, D] (any strides with a unit last dim). Returns o: [B, T, H, D]."""
    B, H, T, D = q.shape
    KVH = k.shape[1]
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
    o = torch.empty(B, T, H, D, dtype=q.dtype, device=q.device)
    kern = _attn_fwd[(triton.cdiv(T, bm), B * H, D // dv)](
        q, k, v, o, T, scale * 1.4426950408889634,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), o.stride(0), o.stride(1), o.stride(2),
        H=H, REP=H // KVH, D=D, BM=bm, BN=bn, BD=bd, DV=dv, num_warps=warps, num_stages=stages)
    if info is not None:
        info["regs"], info["spills"] = kern.n_regs, kern.n_spills
    return o
