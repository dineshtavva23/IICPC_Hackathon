"""Gated DeltaNet prefill: the chunkwise (WY / UT-transform) algorithm in two Triton kernels.

The sequence is cut into chunks of BT = 32 tokens (the tail is zero-padded: k = v = q = 0, g = 0, beta = 0, which
contributes nothing, exactly like the reference).

Kernel 1, _chunk_prep (parallel over every chunk of every head): from qkv/a/b it computes the l2-normalized q, k,
g, beta, and the in-chunk cumulative log-decay gc, then
    decay[i,j] = exp(gc_i - gc_j) for j <= i
    A          = beta_i (k_i . k_j) decay[i,j]          strictly lower triangular
    attn       = (q_i . k_j) decay[i,j]                 lower triangular incl. diagonal
    (I + A)^-1 blockwise (the idea of flash-linear-attention's solve_tril): split A into its two 16x16 diagonal
               blocks Ad and the off-diagonal block Ao; invert I + Ad with the iteration X <- I - Ad X (16x16 blocks
               are nilpotent of order 16, so 15 steps are exact, and row by row it performs the same operations as
               forward substitution, so it is equally stable), then merge: inv = X - X Ao X.
               (A power-series product (I - A)(I + A^2)(I + A^4)... is exact in theory but its terms grow like
               binomial coefficients on real activations and cancel catastrophically in fp32.)
    u = (I + A)^-1 (beta v),   w = (I + A)^-1 (beta k e^gc),   qd = q e^gc,   kd = k e^(gc_last - gc)
and writes them to fp32 scratch.

Kernel 2, _chunk_scan (parallel over heads and BV-wide slices of the value dimension, sequential over chunks): keeps
its [128, BV] slice of the state S in registers for the whole sequence and per chunk does
    vn = u - w S,   o = qd S + attn vn,   S = e^(gc_last) S + kd^T vn
writing o in bf16 and the final S in fp32.

Precision: A and its inverse are always computed in fp32 (IEEE). With LOWP=True every other matmul takes fp16 inputs
and accumulates in fp32 (the T4 has fp16 tensor cores but no fp32/tf32 ones), and the scratch tensors are fp16; the
state S itself always stays fp32.
"""
import torch
import triton
import triton.language as tl

BT = 32      # chunk length; the algorithm is exact for any chunk length (the blockwise inverse assumes BT = 32)
LOWP = True  # fp16-input / fp32-accumulate matmuls outside the inverse
BV = 32      # value-dimension slice per scan program
PREP_WARPS = 4
SCAN_WARPS = 4


@triton.jit
def _mm(a, b, LOWP: tl.constexpr):
    if LOWP:
        return tl.dot(a.to(tl.float16), b.to(tl.float16), out_dtype=tl.float32)
    else:
        return tl.dot(a, b, input_precision="ieee")


@triton.jit
def _chunk_prep_kernel(qkv_ptr, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr,
                       u_ptr, w_ptr, qd_ptr, kd_ptr, attn_ptr, cd_ptr,
                       T, NT, scale, H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr,
                       LOWP: tl.constexpr):
    i = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    bi = bh // H
    h = bh % H
    r = tl.arange(0, BT)
    t = i * BT + r
    tm = t < T
    C: tl.constexpr = 3 * H * D

    # The head dimension is handled as two 64-wide halves everywhere: fp32 tl.dot operands of 64x128 overflow the
    # 64 KB of shared memory a T4 has, 64x64 halves fit comfortably.
    DH: tl.constexpr = D // 2
    dh = tl.arange(0, DH)
    row = qkv_ptr + (bi * T + t)[:, None] * C
    m2 = tm[:, None]
    q0 = tl.load(row + h * D + dh[None, :], mask=m2, other=0.0).to(tl.float32)
    q1 = tl.load(row + h * D + DH + dh[None, :], mask=m2, other=0.0).to(tl.float32)
    k0 = tl.load(row + H * D + h * D + dh[None, :], mask=m2, other=0.0).to(tl.float32)
    k1 = tl.load(row + H * D + h * D + DH + dh[None, :], mask=m2, other=0.0).to(tl.float32)
    v0 = tl.load(row + 2 * H * D + h * D + dh[None, :], mask=m2, other=0.0).to(tl.float32)
    v1 = tl.load(row + 2 * H * D + h * D + DH + dh[None, :], mask=m2, other=0.0).to(tl.float32)
    rq = tl.rsqrt(tl.sum(q0 * q0, axis=1) + tl.sum(q1 * q1, axis=1) + 1e-6) * scale
    rk = tl.rsqrt(tl.sum(k0 * k0, axis=1) + tl.sum(k1 * k1, axis=1) + 1e-6)
    q0 = q0 * rq[:, None]
    q1 = q1 * rq[:, None]
    k0 = k0 * rk[:, None]
    k1 = k1 * rk[:, None]

    ab = (bi * T + t) * H + h
    x = tl.load(a_ptr + ab, mask=tm, other=0.0).to(tl.float32) + tl.load(dt_bias_ptr + h)
    softplus = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    g = tl.where(tm, -tl.exp(tl.load(A_log_ptr + h)) * softplus, 0.0)
    beta = tl.where(tm, 1.0 / (1.0 + tl.exp(-tl.load(b_ptr + ab, mask=tm, other=0.0).to(tl.float32))), 0.0)
    gc = tl.cumsum(g, axis=0)
    gc_last = tl.sum(tl.where(r == BT - 1, gc, 0.0), axis=0)

    lower = r[:, None] >= r[None, :]
    strict = r[:, None] > r[None, :]
    decay = tl.exp(tl.where(lower, gc[:, None] - gc[None, :], float("-inf")))
    kk = tl.dot(k0, tl.trans(k0), input_precision="ieee") + tl.dot(k1, tl.trans(k1), input_precision="ieee")
    qk = _mm(q0, tl.trans(k0), LOWP) + _mm(q1, tl.trans(k1), LOWP)
    A = tl.where(strict, kk * beta[:, None] * decay, 0.0)
    attn = qk * decay

    eye = (r[:, None] == r[None, :]).to(tl.float32)
    blk = (r[:, None] // 16) == (r[None, :] // 16)
    Ad = tl.where(blk, A, 0.0)                         # the two 16x16 diagonal blocks
    Ao = A - Ad                                        # the lower-left 16x16 block
    inv = eye
    for _ in range(15):                                # after step n, local rows <= n of each block are final
        inv = eye - tl.dot(Ad, inv, input_precision="ieee")
    inv = inv - tl.dot(inv, tl.dot(Ao, inv, input_precision="ieee"), input_precision="ieee")

    eg = tl.exp(gc)
    u0 = _mm(inv, v0 * beta[:, None], LOWP)
    u1 = _mm(inv, v1 * beta[:, None], LOWP)
    wk = (beta * eg)[:, None]
    w0 = _mm(inv, k0 * wk, LOWP)
    w1 = _mm(inv, k1 * wk, LOWP)
    ST = u_ptr.dtype.element_ty
    ekd = tl.exp(gc_last - gc)[:, None]

    rowoff = (bh * NT * BT + i * BT + r)[:, None] * D
    tl.store(u_ptr + rowoff + dh[None, :], u0.to(ST))
    tl.store(u_ptr + rowoff + DH + dh[None, :], u1.to(ST))
    tl.store(w_ptr + rowoff + dh[None, :], w0.to(ST))
    tl.store(w_ptr + rowoff + DH + dh[None, :], w1.to(ST))
    tl.store(qd_ptr + rowoff + dh[None, :], (q0 * eg[:, None]).to(ST))
    tl.store(qd_ptr + rowoff + DH + dh[None, :], (q1 * eg[:, None]).to(ST))
    tl.store(kd_ptr + rowoff + dh[None, :], (k0 * ekd).to(ST))
    tl.store(kd_ptr + rowoff + DH + dh[None, :], (k1 * ekd).to(ST))
    tl.store(attn_ptr + (bh * NT + i) * BT * BT + r[:, None] * BT + r[None, :], attn.to(ST))
    tl.store(cd_ptr + bh * NT + i, tl.exp(gc_last))


@triton.jit
def _chunk_scan_kernel(u_ptr, w_ptr, qd_ptr, kd_ptr, attn_ptr, cd_ptr, o_ptr, S_ptr, T, NT,
                       H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
                       LOWP: tl.constexpr):
    pid_v = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    bi = bh // H
    h = bh % H
    DH: tl.constexpr = D // 2
    r = tl.arange(0, BT)
    dh = tl.arange(0, DH)
    dv = pid_v * BV + tl.arange(0, BV)
    S0 = tl.zeros([DH, BV], dtype=tl.float32)          # state rows (key dims) 0..63
    S1 = tl.zeros([DH, BV], dtype=tl.float32)          # state rows 64..127
    for i in range(NT):
        rows = (bh * NT * BT + i * BT + r)[:, None] * D
        w0 = tl.load(w_ptr + rows + dh[None, :])
        w1 = tl.load(w_ptr + rows + DH + dh[None, :])
        u = tl.load(u_ptr + rows + dv[None, :])
        vn = u.to(tl.float32) - _mm(w0, S0, LOWP) - _mm(w1, S1, LOWP)
        qd0 = tl.load(qd_ptr + rows + dh[None, :])
        qd1 = tl.load(qd_ptr + rows + DH + dh[None, :])
        at = tl.load(attn_ptr + (bh * NT + i) * BT * BT + r[:, None] * BT + r[None, :])
        o = _mm(qd0, S0, LOWP) + _mm(qd1, S1, LOWP) + _mm(at, vn, LOWP)
        kd0 = tl.load(kd_ptr + rows + dh[None, :])
        kd1 = tl.load(kd_ptr + rows + DH + dh[None, :])
        cd = tl.load(cd_ptr + bh * NT + i)
        S0 = S0 * cd + _mm(tl.trans(kd0), vn, LOWP)
        S1 = S1 * cd + _mm(tl.trans(kd1), vn, LOWP)
        t = i * BT + r
        tl.store(o_ptr + ((bi * T + t) * H + h)[:, None] * D + dv[None, :], o.to(o_ptr.dtype.element_ty),
                 mask=(t < T)[:, None])
    sb = S_ptr + bh * D * D
    tl.store(sb + dh[:, None] * D + dv[None, :], S0)
    tl.store(sb + (DH + dh)[:, None] * D + dv[None, :], S1)


def _prep(qkv, a, b, A_log, dt_bias, lowp=LOWP, warps=PREP_WARPS, info=None):
    B, T, C = qkv.shape
    H = A_log.numel()
    D = C // (3 * H)
    NT = triton.cdiv(T, BT)
    f32 = dict(dtype=torch.float32, device=qkv.device)
    sd = dict(dtype=torch.float16 if lowp else torch.float32, device=qkv.device)
    u = torch.empty(B * H, NT * BT, D, **sd)
    w = torch.empty_like(u)
    qd = torch.empty_like(u)
    kd = torch.empty_like(u)
    attn = torch.empty(B * H, NT, BT, BT, **sd)
    cd = torch.empty(B * H, NT, **f32)
    k = _chunk_prep_kernel[(NT, B * H)](qkv, a, b, A_log, dt_bias, u, w, qd, kd, attn, cd, T, NT, D ** -0.5,
                                         H=H, D=D, BT=BT, LOWP=lowp, num_warps=warps, num_stages=1)
    if info is not None:
        info["prep"] = (k.n_regs, k.n_spills, k.metadata.shared)
    return u, w, qd, kd, attn, cd


def _scan(qkv, H, parts, lowp=LOWP, bv=BV, warps=SCAN_WARPS, info=None):
    B, T, C = qkv.shape
    D = C // (3 * H)
    NT = triton.cdiv(T, BT)
    o = torch.empty(B, T, H, D, dtype=qkv.dtype, device=qkv.device)
    state = torch.empty(B, H, D, D, dtype=torch.float32, device=qkv.device)
    k = _chunk_scan_kernel[(D // bv, B * H)](*parts, o, state, T, NT,
                                             H=H, D=D, BT=BT, BV=bv, LOWP=lowp, num_warps=warps, num_stages=1)
    if info is not None:
        info["scan"] = (k.n_regs, k.n_spills, k.metadata.shared)
    return o, state


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    return _scan(qkv, A_log.numel(), _prep(qkv, a, b, A_log, dt_bias))


def run(qkv, a, b, A_log, dt_bias, lowp=LOWP, bv=BV, pw=PREP_WARPS, sw=SCAN_WARPS, info=None):
    """gdn_prefill with explicit settings, for tools/bench_prefill.py."""
    parts = _prep(qkv, a, b, A_log, dt_bias, lowp, pw, info)
    return _scan(qkv, A_log.numel(), parts, lowp, bv, sw, info)


def profile_parts(qkv, a, b, A_log, dt_bias, timer, lowp=LOWP, bv=BV, pw=PREP_WARPS, sw=SCAN_WARPS):
    """Per-kernel times, for tools/bench_prefill.py."""
    parts = _prep(qkv, a, b, A_log, dt_bias, lowp, pw)
    return {"prep": timer(lambda: _prep(qkv, a, b, A_log, dt_bias, lowp, pw)),
            "scan": timer(lambda: _scan(qkv, A_log.numel(), parts, lowp, bv, sw))}
