"""Int8 weight-only linear layer for the decode step: y = x @ (q * scale).

Decode multiplies a few rows (one per sequence) by every weight matrix, so it is bound by reading the weights. The
weights are stored transposed, [K, N] int8, with one fp32 scale per output column (symmetric, absmax / 127), which
halves the bytes read per step. Both kernels stream [BK, BN] int8 tiles (contiguous along N, coalesced), convert them
in registers and apply the column scales once at the end:
  * M == 1: a GEMV on the CUDA cores (broadcast multiply, reduce over K), fp32 accumulation. It also takes an
    unquantized [K, N] fp16 weight: for the output head (N = 248,320) it streams that faster than cuBLAS's GEMV;
  * M > 1: x [BM, BK] @ w [BK, BN] on the tensor cores in fp16 with fp32 accumulation (M padded in registers only).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _w8_gemv_kernel(x_ptr, w_ptr, s_ptr, y_ptr, N, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                    SCALED: tl.constexpr):
    """y[n] = (sum_k x[k] w[k, n]) * s[n] for one row x; w is int8 (SCALED) or fp16/bf16 (no scales)."""
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    nm = n < N
    wp = w_ptr + k[:, None].to(tl.int64) * N + n[None, :]
    acc = tl.zeros([BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        x = tl.load(x_ptr + k0 + k).to(tl.float32)
        w = tl.load(wp + k0 * N, mask=nm[None, :], other=0).to(tl.float32)
        acc += tl.sum(w * x[:, None], axis=0)
    if SCALED:
        acc = acc * tl.load(s_ptr + n, mask=nm, other=0.0)
    tl.store(y_ptr + n, acc.to(y_ptr.dtype.element_ty), mask=nm)


@triton.jit
def _w8_mm_kernel(x_ptr, w_ptr, s_ptr, y_ptr, M, N, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                  BK: tl.constexpr):
    pn = tl.program_id(0)
    pm = tl.program_id(1)
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    mm = (m < M)[:, None]
    nm = (n < N)[None, :]
    xp = x_ptr + m[:, None] * K + k[None, :]
    wp = w_ptr + k[:, None].to(tl.int64) * N + n[None, :]
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        x = tl.load(xp + k0, mask=mm, other=0.0)
        w = tl.load(wp + k0 * N, mask=nm, other=0)
        acc += tl.dot(x, w.to(x.dtype), out_dtype=tl.float32)
    s = tl.load(s_ptr + n, mask=n < N, other=0.0)
    tl.store(y_ptr + m[:, None] * N + n[None, :], (acc * s[None, :]).to(y_ptr.dtype.element_ty), mask=mm & nm)


def quantize(w):
    """[N, K] float weight -> (int8 [K, N] transposed, fp32 scale [N])."""
    wf = w.float()
    s = wf.abs().amax(1).clamp_min(1e-8) / 127.0
    q = torch.round(wf / s[:, None]).clamp_(-127, 127).to(torch.int8).t().contiguous()
    return q, s.contiguous()


# (BN, BK, warps, stages); tools/bench_w8.py sweeps them
GEMV_CFG = (128, 128, 4, 1)
MM_CFG = (64, 64, 4, 2)


def linear_w8(x, q, s, cfg=None):
    """x [..., K] fp16/bf16, q [K, N] int8 with s [N] fp32 scales (or q [K, N] fp16/bf16 with s None, M == 1 only)
    -> [..., N] in x's dtype."""
    K, N = q.shape
    assert x.shape[-1] == K
    x2 = x.reshape(-1, K).contiguous()
    M = x2.shape[0]
    y = torch.empty(M, N, device=x.device, dtype=x.dtype)
    if M == 1:
        BN, BK, nw, ns = cfg or GEMV_CFG
        assert K % BK == 0
        _w8_gemv_kernel[(triton.cdiv(N, BN),)](x2, q, q if s is None else s, y, N, K=K, BN=BN, BK=BK,
                                               SCALED=s is not None, num_warps=nw, num_stages=ns)
    else:
        BN, BK, nw, ns = cfg or MM_CFG
        assert K % BK == 0
        BM = 16 if M <= 16 else (32 if M <= 32 else 64)
        _w8_mm_kernel[(triton.cdiv(N, BN), triton.cdiv(M, BM))](x2, q, s, y, M, N, K=K, BM=BM, BN=BN, BK=BK,
                                                                num_warps=nw, num_stages=ns)
    return y.reshape(*x.shape[:-1], N)
