"""Int8 weight-only linear layer for the decode step: y = x @ (q * scale)^T.

Decode multiplies a few rows (one per sequence) by every weight matrix, so it is bound by reading the weights. The
weights are stored as int8 with one fp32 scale per output row (symmetric, absmax / 127), which halves the bytes read
per step. The kernel streams a [BN, BK] int8 tile per step along K (contiguous, coalesced), converts it to fp16 in
registers, multiplies it with the [BM, BK] activation tile on the tensor cores with fp32 accumulation, and applies the
row scales once at the end. M (the batch) is padded to the tensor-core tile in registers only.
"""
import torch
import triton
import triton.language as tl

BK = 128


@triton.jit
def _w8_kernel(x_ptr, w_ptr, s_ptr, y_ptr, M, N, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
               BK: tl.constexpr):
    pn = tl.program_id(0)
    pm = tl.program_id(1)
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    mm = (m < M)[:, None]
    nm = (n < N)[:, None]
    xp = x_ptr + m[:, None] * K + k[None, :]
    wp = w_ptr + n.to(tl.int64)[:, None] * K + k[None, :]
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        x = tl.load(xp + k0, mask=mm, other=0.0)
        w = tl.load(wp + k0, mask=nm, other=0)
        acc += tl.dot(x, tl.trans(w.to(x.dtype)), out_dtype=tl.float32)
    s = tl.load(s_ptr + n, mask=n < N, other=0.0)
    y = acc * s[None, :]
    tl.store(y_ptr + m[:, None] * N + n[None, :], y.to(y_ptr.dtype.element_ty), mask=mm & (n < N)[None, :])


def quantize(w):
    """[N, K] float weight -> (int8 [N, K], fp32 scale [N])."""
    wf = w.float()
    s = wf.abs().amax(1).clamp_min(1e-8) / 127.0
    q = torch.round(wf / s[:, None]).clamp_(-127, 127).to(torch.int8).contiguous()
    return q, s.contiguous()


def linear_w8(x, q, s, bn=None, warps=None):
    """x [..., K] fp16/bf16 contiguous, q [N, K] int8, s [N] fp32 -> [..., N] in x's dtype."""
    K = x.shape[-1]
    N = q.shape[0]
    assert K % BK == 0 and q.shape[1] == K
    x2 = x.reshape(-1, K).contiguous()
    M = x2.shape[0]
    y = torch.empty(M, N, device=x.device, dtype=x.dtype)
    BM = 16 if M <= 16 else (32 if M <= 32 else 64)
    BN = bn or (16 if N <= 4096 else 64)       # small N: narrow tiles so every SM gets work
    _w8_kernel[(triton.cdiv(N, BN), triton.cdiv(M, BM))](x2, q, s, y, M, N, K=K, BM=BM, BN=BN, BK=BK,
                                                         num_warps=warps or 4, num_stages=3)
    return y.reshape(*x.shape[:-1], N)
