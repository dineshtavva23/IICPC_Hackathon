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


@triton.jit
def _w8g_gemv_kernel(x_ptr, w_ptr, s_ptr, y_ptr, N, NG, GPS, G: tl.constexpr, BN: tl.constexpr,
                     ATOMIC: tl.constexpr):
    """y[n] (+)= sum over this program's K groups of (sum_k x[k] q[k, n]) * s[group, n]. Grid (N blocks, K splits):
    program (pn, pk) covers groups pk*GPS .. pk*GPS + GPS - 1 (of NG); with ATOMIC the partial sums are added to a
    zeroed fp32 y."""
    pn = tl.program_id(0)
    pk = tl.program_id(1)
    n = pn * BN + tl.arange(0, BN)
    k = tl.arange(0, G)
    nm = n < N
    acc = tl.zeros([BN], dtype=tl.float32)
    g0 = pk * GPS
    for gi in range(0, GPS):
        g = g0 + gi
        ok = g < NG
        x = tl.load(x_ptr + g * G + k, mask=(k < G) & ok, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + (g * G + k)[:, None].to(tl.int64) * N + n[None, :], mask=nm[None, :] & ok,
                    other=0).to(tl.float32)
        sc = tl.load(s_ptr + g.to(tl.int64) * N + n, mask=nm & ok, other=0.0)
        acc += tl.sum(w * x[:, None], axis=0) * sc
    if ATOMIC:
        tl.atomic_add(y_ptr + n, acc, mask=nm)
    else:
        tl.store(y_ptr + n, acc.to(y_ptr.dtype.element_ty), mask=nm)


G8 = 64            # weights per scale (along K) for the grouped layout
TARGET_PROGRAMS = 160
BN8 = 128


def quantize_g(w, G=None):
    """[N, K] float weight -> (int8 [K, N] transposed, fp32 scales [K / G, N]): one scale per G inputs per output."""
    G = G or G8
    N, K = w.shape
    assert K % G == 0
    wf = w.float().view(N, K // G, G)
    s = wf.abs().amax(-1).clamp_min(1e-8) / 127.0                              # [N, K/G]
    q = torch.round(wf / s[..., None]).clamp_(-127, 127).to(torch.int8).view(N, K)
    return q.t().contiguous(), s.t().contiguous()


def linear_w8g(x, q, s):
    """One row x [1, K] (any float dtype) @ grouped int8 weight -> [1, N]. Narrow outputs are split along K so the
    GPU has enough programs; those return fp32 (partial sums are added atomically), the others x's dtype."""
    K, N = q.shape
    NG = s.shape[0]
    G = K // NG
    x2 = x.reshape(-1, K).contiguous()
    assert x2.shape[0] == 1
    nb = triton.cdiv(N, BN8)
    split = max(1, min(NG, triton.cdiv(TARGET_PROGRAMS, nb)))
    gps = triton.cdiv(NG, split)
    split = triton.cdiv(NG, gps)
    if split > 1:
        y = torch.zeros(1, N, device=x.device, dtype=torch.float32)
    else:
        y = torch.empty(1, N, device=x.device, dtype=x.dtype)
    _w8g_gemv_kernel[(nb, split)](x2, q, s, y, N, NG, gps, G=G, BN=BN8, ATOMIC=split > 1, num_warps=4)
    return y.reshape(*x.shape[:-1], N)


@triton.jit
def _w8g_mm_kernel(x_ptr, w_ptr, s_ptr, y_ptr, M, N, NG, G: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """y[m, n] = sum over groups g of (x[m, g-block] @ q[g-block, n]) * s[g, n] on the tensor cores: the int8 tile is
    converted to x's dtype (exact: |q| <= 127), each group's partial product is scaled once, fp32 accumulation."""
    pn = tl.program_id(0)
    pm = tl.program_id(1)
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    k = tl.arange(0, G)
    mm_ = m < M
    nm = n < N
    K = NG * G
    xp = x_ptr + (m[:, None] * K + k[None, :])           # int32 tile offsets, built once; scalar steps per group
    wp = w_ptr + (k[:, None] * N + n[None, :])
    sp = s_ptr + n
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for g in range(0, NG):
        x = tl.load(xp, mask=mm_[:, None], other=0.0)
        w = tl.load(wp, mask=nm[None, :], other=0)
        sc = tl.load(sp, mask=nm, other=0.0)
        acc += tl.dot(x, w.to(x.dtype), out_dtype=tl.float32) * sc[None, :]
        xp += G
        wp += G * N
        sp += N
    tl.store(y_ptr + (m[:, None] * N + n[None, :]), acc.to(y_ptr.dtype.element_ty), mask=mm_[:, None] & nm[None, :])


MMG_BN = 64
MMG_WARPS = 4
MMG_STAGES = 2


def linear_w8g_mm(x, q, s):
    """Several rows x [..., K] (fp16/bf16) @ grouped int8 weight -> [..., N] in x's dtype (batched decode)."""
    K, N = q.shape
    NG = s.shape[0]
    x2 = x.reshape(-1, K).contiguous()
    M = x2.shape[0]
    BM = 16 if M <= 16 else (32 if M <= 32 else 64)
    y = torch.empty(M, N, device=x.device, dtype=x.dtype)
    _w8g_mm_kernel[(triton.cdiv(N, MMG_BN), triton.cdiv(M, BM))](x2, q, s, y, M, N, NG, G=K // NG, BM=BM, BN=MMG_BN,
                                                                 num_warps=MMG_WARPS, num_stages=MMG_STAGES)
    return y.reshape(*x.shape[:-1], N)


def quantize(w):
    """[N, K] float weight -> (int8 [K, N] transposed, fp32 scale [N])."""
    wf = w.float()
    s = wf.abs().amax(1).clamp_min(1e-8) / 127.0
    q = torch.round(wf / s[:, None]).clamp_(-127, 127).to(torch.int8).t().contiguous()
    return q, s.contiguous()


# (BN, BK, warps, stages); tools/bench_w8.py sweeps them
GEMV_CFG = (256, 64, 4, 1)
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
