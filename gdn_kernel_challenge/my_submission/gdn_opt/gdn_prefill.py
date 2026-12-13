"""Gated DeltaNet prefill: the chunkwise (WY / UT-transform) algorithm in four Triton kernels.

The sequence is cut into chunks of BT = 32 tokens (the tail is zero-padded: k = v = q = 0, g = 0, beta = 0, which
contributes nothing, exactly like the reference).

Kernel 1, _chunk_a (parallel over every chunk of every head): from q, k, a, b it computes the l2 norms of q and k,
g, beta and the in-chunk cumulative log-decay gc, then
    decay[i,j] = exp(gc_i - gc_j) for j <= i
    A          = beta_i (k_i . k_j) decay[i,j]          strictly lower triangular
    attn       = (q_i . k_j) decay[i,j]                 lower triangular incl. diagonal
    (I + A)^-1 blockwise (the idea of flash-linear-attention's solve_tril): the kernel works on the chunk's two
               16-token halves, so A = [[A00, 0], [A10, A11]]; it inverts I + A00 and I + A11 with the iteration
               X <- I - Ann X on 16x16 tiles (strictly lower 16x16 blocks are nilpotent of order 16, so 15 steps are
               exact, and row by row it performs the same operations as forward substitution, so it is equally
               stable; the two chains are interleaved), then the lower-left block is -X11 A10 X00. The always-zero
               upper-right blocks of A and attn are never computed.
               (A power-series product (I - A)(I + A^2)(I + A^4)... is exact in theory but its terms grow like
               binomial coefficients on real activations and cancel catastrophically in fp32.)
It stores inv, attn and the per-token vectors gc, beta, 1/|q|, 1/|k|.

Kernel 2, _chunk_uw (parallel over chunks, heads and 64-wide halves of the head dimension):
    u = inv (beta v),   w = inv (beta k e^gc),   qd = q e^gc,   kd = k e^(gc_last - gc)
Splitting this out of kernel 1 keeps each kernel's live tiles small enough to avoid register spills.

Kernel 3, _chunk_h (parallel over heads and BV-wide slices of the value dimension, sequential over chunks): keeps
its [128, BV] slice of the state S in registers for the whole sequence and per chunk stores the chunk's starting
state h_i, then does
    vn = u - w S,   S = e^(gc_last) S + kd^T vn
and finally writes S in fp32. Only the recurrence is inside the sequential loop.

Kernel 4, _chunk_o (parallel over chunks, heads and value slices): o = qd h_i + attn vn, written in the input dtype.
(Splitting the state pass from the output pass follows flash-linear-attention's chunk_fwd_h / chunk_fwd_o.)

Precision: kernel 1 is entirely fp32 (IEEE): k k^T, q k^T and the inverse. With LOWP=True the matmuls of kernels 2
and 3 take fp16 inputs and accumulate in fp32 (the T4 has fp16 tensor cores but no fp32/tf32 ones), and the scratch
tensors are fp16; the state S itself always stays fp32.

Registers: kernel 1 streams q and k through in BK-column slices (one pass for the norms, one per 16x16 Gram block),
so it never holds whole 32x128 tiles; holding them made it spill heavily on sm_75. Kernel 3 is software-pipelined
(num_stages=2): the next chunk's w, u and kd are loaded while the current state update runs.

Addressing: per-program bases are int64 scalars, per-element tile offsets are int32 (fewer registers).
"""
import torch
import triton
import triton.language as tl

BT = 32         # chunk length; the algorithm is exact for any chunk length (the blockwise inverse assumes BT = 32)
LOWP = True     # fp16-input / fp32-accumulate matmuls outside the inverse
BK = 32         # column slice width for the Gram matrices in kernel 1
BV = 32         # value-dimension slice per state-pass program
A_WARPS = 4
UW_WARPS = 4
SCAN_WARPS = 8   # h kernel
H_STAGES = 2     # prefetch the next chunk's w / u / kd while the state update runs
BVO = 32
O_WARPS = 8      # 4 warps spill registers in the fp16 output matmuls on sm_75


@triton.jit
def _mm(a, b, LOWP: tl.constexpr):
    if LOWP:
        return tl.dot(a.to(tl.float16), b.to(tl.float16), out_dtype=tl.float32)
    else:
        return tl.dot(a, b, input_precision="ieee")


@triton.jit
def _gram(xb, yb, tx, ty, mx, my, rx, ry, D: tl.constexpr, BK: tl.constexpr, C: tl.constexpr):
    """(x * rx) (y * ry)^T over the D head dims for two 16-row token blocks, fp32."""
    dk = tl.arange(0, BK)
    acc = tl.zeros([16, 16], dtype=tl.float32)
    for c in range(0, D, BK):
        xs = tl.load(xb + c + (tx * C)[:, None] + dk[None, :], mask=mx[:, None], other=0.0).to(tl.float32)
        ys = tl.load(yb + c + (ty * C)[:, None] + dk[None, :], mask=my[:, None], other=0.0).to(tl.float32)
        acc += tl.dot(xs * rx[:, None], tl.trans(ys * ry[:, None]), input_precision="ieee")
    return acc


@triton.jit
def _sqnorm(xb, t, m, D: tl.constexpr, BK: tl.constexpr, C: tl.constexpr):
    dk = tl.arange(0, BK)
    acc = tl.zeros([16], dtype=tl.float32)
    for c in range(0, D, BK):
        xs = tl.load(xb + c + (t * C)[:, None] + dk[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(xs * xs, axis=1)
    return acc


@triton.jit
def _chunk_a_kernel(qkv_ptr, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr, inv_ptr, attn_ptr, vec_ptr,
                    T, NT, scale, H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr):
    """Per chunk, on its two 16-token halves (0 = first, 1 = second): only the lower blocks are non-zero."""
    i = tl.program_id(0)
    bh = tl.program_id(1)
    bi = bh // H
    h = bh % H
    C: tl.constexpr = 3 * H * D
    r = tl.arange(0, 16)
    t0 = i * BT + r
    t1 = t0 + 16
    m0 = t0 < T
    m1 = t1 < T
    qb = qkv_ptr + bi.to(tl.int64) * T * C + h * D
    kb = qb + H * D

    rq0 = tl.rsqrt(_sqnorm(qb, t0, m0, D, BK, C) + 1e-6) * scale
    rq1 = tl.rsqrt(_sqnorm(qb, t1, m1, D, BK, C) + 1e-6) * scale
    rk0 = tl.rsqrt(_sqnorm(kb, t0, m0, D, BK, C) + 1e-6)
    rk1 = tl.rsqrt(_sqnorm(kb, t1, m1, D, BK, C) + 1e-6)
    kk00 = _gram(kb, kb, t0, t0, m0, m0, rk0, rk0, D, BK, C)
    kk10 = _gram(kb, kb, t1, t0, m1, m0, rk1, rk0, D, BK, C)
    kk11 = _gram(kb, kb, t1, t1, m1, m1, rk1, rk1, D, BK, C)
    qk00 = _gram(qb, kb, t0, t0, m0, m0, rq0, rk0, D, BK, C)
    qk10 = _gram(qb, kb, t1, t0, m1, m0, rq1, rk0, D, BK, C)
    qk11 = _gram(qb, kb, t1, t1, m1, m1, rq1, rk1, D, BK, C)

    nA = -tl.exp(tl.load(A_log_ptr + h))
    dtb = tl.load(dt_bias_ptr + h)
    ab0 = (bi * T + t0) * H + h
    ab1 = (bi * T + t1) * H + h
    x0 = tl.load(a_ptr + ab0, mask=m0, other=0.0).to(tl.float32) + dtb
    x1 = tl.load(a_ptr + ab1, mask=m1, other=0.0).to(tl.float32) + dtb
    g0 = tl.where(m0, nA * tl.where(x0 > 20.0, x0, tl.log(1.0 + tl.exp(x0))), 0.0)
    g1 = tl.where(m1, nA * tl.where(x1 > 20.0, x1, tl.log(1.0 + tl.exp(x1))), 0.0)
    beta0 = tl.where(m0, 1.0 / (1.0 + tl.exp(-tl.load(b_ptr + ab0, mask=m0, other=0.0).to(tl.float32))), 0.0)
    beta1 = tl.where(m1, 1.0 / (1.0 + tl.exp(-tl.load(b_ptr + ab1, mask=m1, other=0.0).to(tl.float32))), 0.0)
    gc0 = tl.cumsum(g0, axis=0)
    gc1 = tl.cumsum(g1, axis=0) + tl.sum(g0, axis=0)

    lower = r[:, None] >= r[None, :]
    strict = r[:, None] > r[None, :]
    d00 = tl.exp(tl.where(lower, gc0[:, None] - gc0[None, :], float("-inf")))
    d11 = tl.exp(tl.where(lower, gc1[:, None] - gc1[None, :], float("-inf")))
    d10 = tl.exp(gc1[:, None] - gc0[None, :])                       # every key of half 0 precedes half 1
    A00 = tl.where(strict, kk00 * beta0[:, None] * d00, 0.0)
    A11 = tl.where(strict, kk11 * beta1[:, None] * d11, 0.0)
    A10 = kk10 * beta1[:, None] * d10

    # (I + A)^-1 for A = [[A00, 0], [A10, A11]] with A00, A11 strictly lower triangular:
    # diagonal blocks by 15 steps of inv = I - A inv (after step n, rows <= n are exact: forward substitution);
    # the two independent chains run interleaved. Lower-left block: -inv11 A10 inv00.
    eye = (r[:, None] == r[None, :]).to(tl.float32)
    inv00 = eye
    inv11 = eye
    for _ in range(15):
        inv00 = eye - tl.dot(A00, inv00, input_precision="ieee")
        inv11 = eye - tl.dot(A11, inv11, input_precision="ieee")
    inv10 = -tl.dot(inv11, tl.dot(A10, inv00, input_precision="ieee"), input_precision="ieee")

    cb = bh.to(tl.int64) * NT + i
    sq = r[:, None] * BT + r[None, :]
    ib = inv_ptr + cb * BT * BT
    tl.store(ib + sq, inv00)
    tl.store(ib + 16 + sq, tl.zeros([16, 16], dtype=tl.float32))
    tl.store(ib + 16 * BT + sq, inv10)
    tl.store(ib + 16 * BT + 16 + sq, inv11)
    AT = attn_ptr.dtype.element_ty
    atb = attn_ptr + cb * BT * BT
    tl.store(atb + sq, (qk00 * d00).to(AT))
    tl.store(atb + 16 + sq, tl.zeros([16, 16], dtype=AT))
    tl.store(atb + 16 * BT + sq, (qk10 * d10).to(AT))
    tl.store(atb + 16 * BT + 16 + sq, (qk11 * d11).to(AT))
    vb = vec_ptr + cb * 4 * BT
    tl.store(vb + r, gc0)
    tl.store(vb + 16 + r, gc1)
    tl.store(vb + BT + r, beta0)
    tl.store(vb + BT + 16 + r, beta1)
    tl.store(vb + 2 * BT + r, rq0)
    tl.store(vb + 2 * BT + 16 + r, rq1)
    tl.store(vb + 3 * BT + r, rk0)
    tl.store(vb + 3 * BT + 16 + r, rk1)


@triton.jit
def _chunk_uw_kernel(qkv_ptr, inv_ptr, vec_ptr, u_ptr, w_ptr, qd_ptr, kd_ptr, cd_ptr, T, NT,
                     H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr, LOWP: tl.constexpr):
    i = tl.program_id(0)
    bh = tl.program_id(1)
    pd = tl.program_id(2)
    bi = bh // H
    h = bh % H
    C: tl.constexpr = 3 * H * D
    r = tl.arange(0, BT)
    d = pd * BD + tl.arange(0, BD)
    t = i * BT + r
    m2 = (t < T)[:, None]

    cb = bh.to(tl.int64) * NT + i
    inv = tl.load(inv_ptr + cb * BT * BT + r[:, None] * BT + r[None, :])
    vb = vec_ptr + cb * 4 * BT
    gc = tl.load(vb + r)
    beta = tl.load(vb + BT + r)
    rq = tl.load(vb + 2 * BT + r)
    rk = tl.load(vb + 3 * BT + r)
    gc_last = tl.load(vb + BT - 1)

    base = qkv_ptr + bi.to(tl.int64) * T * C + h * D
    tile = (t * C)[:, None] + d[None, :]
    v = tl.load(base + 2 * H * D + tile, mask=m2, other=0.0).to(tl.float32)
    k = tl.load(base + H * D + tile, mask=m2, other=0.0).to(tl.float32) * rk[:, None]
    eg = tl.exp(gc)
    ST = u_ptr.dtype.element_ty
    ob = cb * BT * D
    otile = r[:, None] * D + d[None, :]
    tl.store(u_ptr + ob + otile, _mm(inv, v * beta[:, None], LOWP).to(ST))
    tl.store(w_ptr + ob + otile, _mm(inv, k * (beta * eg)[:, None], LOWP).to(ST))
    tl.store(kd_ptr + ob + otile, (k * tl.exp(gc_last - gc)[:, None]).to(ST))
    q = tl.load(base + tile, mask=m2, other=0.0).to(tl.float32) * (rq * eg)[:, None]
    tl.store(qd_ptr + ob + otile, q.to(ST))
    if pd == 0:
        tl.store(cd_ptr + cb, tl.exp(gc_last))


@triton.jit
def _chunk_h_kernel(u_ptr, w_ptr, kd_ptr, cd_ptr, h_ptr, vn_ptr, S_ptr, NT,
                    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr, LOWP: tl.constexpr):
    """Sequential over chunks: stores each chunk's starting state h_i and vn_i = u_i - w_i h_i, then advances
    S = e^(gc_last) S + kd^T vn. Only what the recurrence needs is inside the loop; o is computed afterwards."""
    pid_v = tl.program_id(0)
    bh = tl.program_id(1)
    DH: tl.constexpr = D // 2
    r = tl.arange(0, BT)
    dh = tl.arange(0, DH)
    dv = pid_v * BV + tl.arange(0, BV)
    tk = r[:, None] * D + dh[None, :]                  # int32 tile offsets, loop invariant
    tv = r[:, None] * D + dv[None, :]
    th = dh[:, None] * D + dv[None, :]
    hb = bh.to(tl.int64) * NT
    HT = h_ptr.dtype.element_ty
    S0 = tl.zeros([DH, BV], dtype=tl.float32)          # state rows (key dims) 0..63
    S1 = tl.zeros([DH, BV], dtype=tl.float32)          # state rows 64..127
    for i in range(NT):
        cb = (hb + i) * BT * D
        hc = (hb + i) * D * D
        tl.store(h_ptr + hc + th, S0.to(HT))
        tl.store(h_ptr + hc + DH * D + th, S1.to(HT))
        w0 = tl.load(w_ptr + cb + tk)
        w1 = tl.load(w_ptr + cb + DH + tk)
        u = tl.load(u_ptr + cb + tv).to(tl.float32)
        vn = u - _mm(w0, S0, LOWP) - _mm(w1, S1, LOWP)
        tl.store(vn_ptr + cb + tv, vn.to(HT))
        kd0 = tl.load(kd_ptr + cb + tk)
        kd1 = tl.load(kd_ptr + cb + DH + tk)
        cd = tl.load(cd_ptr + hb + i)
        S0 = S0 * cd + _mm(tl.trans(kd0), vn, LOWP)
        S1 = S1 * cd + _mm(tl.trans(kd1), vn, LOWP)
    sb = S_ptr + bh.to(tl.int64) * D * D
    tl.store(sb + dh[:, None] * D + dv[None, :], S0)
    tl.store(sb + (DH + dh)[:, None] * D + dv[None, :], S1)


@triton.jit
def _chunk_o_kernel(qd_ptr, attn_ptr, h_ptr, vn_ptr, o_ptr, T, NT,
                    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr, LOWP: tl.constexpr):
    """Parallel over chunks: o_i = qd_i h_i + attn_i vn_i."""
    i = tl.program_id(0)
    bh = tl.program_id(1)
    pid_v = tl.program_id(2)
    bi = bh // H
    h = bh % H
    DH: tl.constexpr = D // 2
    r = tl.arange(0, BT)
    dh = tl.arange(0, DH)
    dv = pid_v * BV + tl.arange(0, BV)
    cbi = bh.to(tl.int64) * NT + i
    cb = cbi * BT * D
    hc = cbi * D * D
    qd0 = tl.load(qd_ptr + cb + r[:, None] * D + dh[None, :])
    qd1 = tl.load(qd_ptr + cb + DH + r[:, None] * D + dh[None, :])
    h0 = tl.load(h_ptr + hc + dh[:, None] * D + dv[None, :])
    h1 = tl.load(h_ptr + hc + DH * D + dh[:, None] * D + dv[None, :])
    at = tl.load(attn_ptr + cbi * BT * BT + r[:, None] * BT + r[None, :])
    vn = tl.load(vn_ptr + cb + r[:, None] * D + dv[None, :])
    o = _mm(qd0, h0, LOWP) + _mm(qd1, h1, LOWP) + _mm(at, vn, LOWP)
    t = i * BT + r
    ob = o_ptr + (bi.to(tl.int64) * T * H + h) * D
    tl.store(ob + (t * H * D)[:, None] + dv[None, :], o.to(o_ptr.dtype.element_ty), mask=(t < T)[:, None])


def _prep(qkv, a, b, A_log, dt_bias, lowp=LOWP, aw=A_WARPS, uw=UW_WARPS, info=None):
    B, T, C = qkv.shape
    H = A_log.numel()
    D = C // (3 * H)
    NT = triton.cdiv(T, BT)
    dev = qkv.device
    sd = torch.float16 if lowp else torch.float32
    inv = torch.empty(B * H, NT, BT, BT, dtype=torch.float32, device=dev)
    attn = torch.empty(B * H, NT, BT, BT, dtype=sd, device=dev)
    vec = torch.empty(B * H, NT, 4, BT, dtype=torch.float32, device=dev)
    k1 = _chunk_a_kernel[(NT, B * H)](qkv, a, b, A_log, dt_bias, inv, attn, vec, T, NT, D ** -0.5,
                                      H=H, D=D, BT=BT, BK=BK, num_warps=aw, num_stages=1)
    u = torch.empty(B * H, NT * BT, D, dtype=sd, device=dev)
    w = torch.empty_like(u)
    qd = torch.empty_like(u)
    kd = torch.empty_like(u)
    cd = torch.empty(B * H, NT, dtype=torch.float32, device=dev)
    BD = D // 2
    k2 = _chunk_uw_kernel[(NT, B * H, D // BD)](qkv, inv, vec, u, w, qd, kd, cd, T, NT,
                                                H=H, D=D, BT=BT, BD=BD, LOWP=lowp, num_warps=uw, num_stages=1)
    if info is not None:
        info["a"] = (k1.n_regs, k1.n_spills)
        info["uw"] = (k2.n_regs, k2.n_spills)
    return u, w, qd, kd, attn, cd


def _scan(qkv, H, parts, lowp=LOWP, bv=BV, sw=SCAN_WARPS, info=None, bvo=BVO, ow=O_WARPS):
    B, T, C = qkv.shape
    D = C // (3 * H)
    NT = triton.cdiv(T, BT)
    u, w, qd, kd, attn, cd = parts
    hst = torch.empty(B * H, NT, D, D, dtype=u.dtype, device=qkv.device)      # state at the start of each chunk
    vn = torch.empty_like(u)
    state = torch.empty(B, H, D, D, dtype=torch.float32, device=qkv.device)
    k1 = _chunk_h_kernel[(D // bv, B * H)](u, w, kd, cd, hst, vn, state, NT,
                                           H=H, D=D, BT=BT, BV=bv, LOWP=lowp, num_warps=sw, num_stages=H_STAGES)
    o = torch.empty(B, T, H, D, dtype=qkv.dtype, device=qkv.device)
    k2 = _chunk_o_kernel[(NT, B * H, D // bvo)](qd, attn, hst, vn, o, T, NT,
                                                H=H, D=D, BT=BT, BV=bvo, LOWP=lowp, num_warps=ow, num_stages=1)
    if info is not None:
        info["h"] = (k1.n_regs, k1.n_spills)
        info["o"] = (k2.n_regs, k2.n_spills)
    return o, state


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    return _scan(qkv, A_log.numel(), _prep(qkv, a, b, A_log, dt_bias))


def run(qkv, a, b, A_log, dt_bias, lowp=LOWP, bv=BV, aw=A_WARPS, uw=UW_WARPS, sw=SCAN_WARPS, info=None, bvo=BVO,
        ow=O_WARPS):
    """gdn_prefill with explicit settings, for tools/bench_prefill.py."""
    parts = _prep(qkv, a, b, A_log, dt_bias, lowp, aw, uw, info)
    return _scan(qkv, A_log.numel(), parts, lowp, bv, sw, info, bvo, ow)


def profile_parts(qkv, a, b, A_log, dt_bias, timer, lowp=LOWP, bv=BV, aw=A_WARPS, uw=UW_WARPS, sw=SCAN_WARPS,
                  bvo=BVO, ow=O_WARPS):
    """Per-stage times, for tools/bench_prefill.py."""
    parts = _prep(qkv, a, b, A_log, dt_bias, lowp, aw, uw)
    return {"prep": timer(lambda: _prep(qkv, a, b, A_log, dt_bias, lowp, aw, uw)),
            "scan": timer(lambda: _scan(qkv, A_log.numel(), parts, lowp, bv, sw, None, bvo, ow))}
