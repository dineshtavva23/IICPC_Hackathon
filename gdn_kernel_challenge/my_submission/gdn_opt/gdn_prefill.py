"""Gated DeltaNet prefill: the chunkwise (WY / UT-transform) algorithm in four Triton kernels.

The sequence is cut into chunks of BT = 32 tokens (the tail is zero-padded: k = v = q = 0, g = 0, beta = 0, which
contributes nothing, exactly like the reference).

Kernel 1, _chunk_a (parallel over every chunk of every head): from q, k, a, b it computes the l2 norms of q and k,
g, beta and the in-chunk cumulative log-decay gc, then
    decay[i,j] = exp(gc_i - gc_j) for j <= i
    A          = beta_i (k_i . k_j) decay[i,j]          strictly lower triangular
    attn       = (q_i . k_j) decay[i,j]                 lower triangular incl. diagonal
    (I + A)^-1 blockwise (the idea of flash-linear-attention's solve_tril): A of the chunk's two 16-token halves
               is block lower triangular, A = [[A00, 0], [A10, A11]]; the kernel inverts I + A00 and I + A11 by
               forward substitution, one row per step (row i = -A[i] - sum_j A[i,j] X[j], a broadcast multiply and a
               reduction: no matmul and so no per-step layout change; the two chains are interleaved), then the
               lower-left block is -X11 A10 X00. (15 matmul steps X <- I - A X on the 16x16 tiles give the same
               result and measured ~3% slower overall.) A is written to the
               (cache-hot) inv buffer and its three 16x16 blocks are read back as separate tiles, since register
               tiles cannot be sliced; the Gram matrices stay one 32x32 pass (computing them per 16x16 block
               reloads q and k and measured ~15% slower overall).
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

Kernel 4, _chunk_o (parallel over chunks and heads): o = qd h_i + attn vn, written in the input dtype. One program
loops over the four 32-wide value slices, so qd and attn are loaded once per chunk instead of once per slice
(7-11% faster overall than one program per slice; a single 128-wide slice spills registers and is 3x slower).
(Splitting the state pass from the output pass follows flash-linear-attention's chunk_fwd_h / chunk_fwd_o.)

Precision: kernel 1 is entirely fp32 (IEEE): k k^T, q k^T and the inverse. With LOWP=True the matmuls of kernels 2
and 3 take fp16 inputs and accumulate in fp32 (the T4 has fp16 tensor cores but no fp32/tf32 ones), and the scratch
tensors are fp16; the state S itself always stays fp32.

Registers: kernel 1 streams q and k through in BK-column slices (one pass for the norms, one for the Gram matrices
k k^T and q k^T), so it never holds whole 32x128 tiles; holding them made it spill heavily on sm_75.

Addressing: per-program bases are int64 scalars, per-element tile offsets are int32 (fewer registers).
"""
import torch
import triton
import triton.language as tl

BT = 32         # chunk length; the algorithm is exact for any chunk length (the blockwise inverse assumes BT = 32).
                # 64 (flash-linear-attention's and TFLA's choice: half the sequential steps and stored states) was
                # tried with a 4x4-block inverse: on sm_75 the doubled tiles spill registers, and even the best
                # spill-free setting was slower per kernel (state pass 2.9 vs 2.3 ms, o 2.2 vs 1.7 ms at 1x4096).
LOWP = True     # fp16-input / fp32-accumulate matmuls outside the inverse
BK = 32         # column slice width for the Gram matrices in kernel 1
BV = 32         # value-dimension slice per state-pass program
A_WARPS = 1      # kernel 1's substitution loop reduces across the program: one warp avoids cross-warp exchanges
UW_WARPS = 4
SCAN_WARPS = 8   # h kernel
BVO = 32
O_WARPS = 4
O_NV = 4         # value slices per output program: qd and attn are loaded once per chunk, not once per slice
O_IMPL = 1       # experiment: 2 = K-looped output kernel (_chunk_o2) with O2_BV-wide value slices
O2_BV = 64
GRAM = 0         # experiment: Gram matrices in kernel 1: 0 = fp32 IEEE (CUDA cores), 3 = three fp16 tensor-core
                 # products of a hi/lo split (~fp32 accuracy), 1 = one fp16 product
O2_BK = 32
O2_WARPS = 4


@triton.jit
def _mm(a, b, LOWP: tl.constexpr):
    if LOWP:
        return tl.dot(a.to(tl.float16), b.to(tl.float16), out_dtype=tl.float32)
    else:
        return tl.dot(a, b, input_precision="ieee")


@triton.jit
def _gram(a, b, GRAM: tl.constexpr):
    """a @ b^T for fp32 tiles. GRAM 0: IEEE fp32. GRAM 3: split x = hi + lo with hi = fp16(x), lo = fp16(x - hi) and
    sum hi hi + hi lo + lo hi on the fp16 tensor cores (the lo lo term is below fp32 rounding). Inputs are scaled by
    2^6 first (exact) so lo stays in fp16's normal range for unit-norm rows. GRAM 1: a single fp16 product."""
    if GRAM == 0:
        return tl.dot(a, tl.trans(b), input_precision="ieee")
    elif GRAM == 1:
        return tl.dot(a.to(tl.float16), tl.trans(b.to(tl.float16)), out_dtype=tl.float32)
    else:
        a = a * 64.0
        b = b * 64.0
        ah = a.to(tl.float16)
        bh = b.to(tl.float16)
        al = (a - ah.to(tl.float32)).to(tl.float16)
        bl = (b - bh.to(tl.float32)).to(tl.float16)
        bht = tl.trans(bh)
        acc = tl.dot(al, bht, out_dtype=tl.float32)
        acc = tl.dot(ah, tl.trans(bl), acc=acc, out_dtype=tl.float32)
        acc = tl.dot(ah, bht, acc=acc, out_dtype=tl.float32)
        return acc * (1.0 / 4096.0)


@triton.jit
def _chunk_a_kernel(qkv_ptr, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr, inv_ptr, attn_ptr, vec_ptr,
                    T, NT, scale, sab, sat, sbb, sbt, H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr,
                    GRAM: tl.constexpr):
    i = tl.program_id(0)
    bh = tl.program_id(1)
    bi = bh // H
    h = bh % H
    C: tl.constexpr = 3 * H * D
    r = tl.arange(0, BT)
    dk = tl.arange(0, BK)
    t = i * BT + r
    tm = t < T
    m2 = tm[:, None]

    qb = qkv_ptr + bi.to(tl.int64) * T * C + h * D
    kb = qb + H * D
    tile = (t * C)[:, None] + dk[None, :]
    sq_q = tl.zeros([BT], dtype=tl.float32)
    sq_k = tl.zeros([BT], dtype=tl.float32)
    for c in range(0, D, BK):                          # pass 1: squared norms
        qs = tl.load(qb + c + tile, mask=m2, other=0.0).to(tl.float32)
        ks = tl.load(kb + c + tile, mask=m2, other=0.0).to(tl.float32)
        sq_q += tl.sum(qs * qs, axis=1)
        sq_k += tl.sum(ks * ks, axis=1)
    rq = tl.rsqrt(sq_q + 1e-6) * scale
    rk = tl.rsqrt(sq_k + 1e-6)
    kk = tl.zeros([BT, BT], dtype=tl.float32)
    qk = tl.zeros([BT, BT], dtype=tl.float32)
    for c in range(0, D, BK):                          # pass 2: Gram matrices of the normalized q, k
        ks = tl.load(kb + c + tile, mask=m2, other=0.0).to(tl.float32) * rk[:, None]
        qs = tl.load(qb + c + tile, mask=m2, other=0.0).to(tl.float32) * rq[:, None]
        kk += _gram(ks, ks, GRAM)
        qk += _gram(qs, ks, GRAM)

    ia = bi.to(tl.int64) * sab + t * sat + h          # a and b may be strided views: (batch, token) strides
    ib_ = bi.to(tl.int64) * sbb + t * sbt + h
    x = tl.load(a_ptr + ia, mask=tm, other=0.0).to(tl.float32) + tl.load(dt_bias_ptr + h)
    softplus = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    g = tl.where(tm, -tl.exp(tl.load(A_log_ptr + h)) * softplus, 0.0)
    beta = tl.where(tm, 1.0 / (1.0 + tl.exp(-tl.load(b_ptr + ib_, mask=tm, other=0.0).to(tl.float32))), 0.0)
    gc = tl.cumsum(g, axis=0)

    lower = r[:, None] >= r[None, :]
    strict = r[:, None] > r[None, :]
    decay = tl.exp(tl.where(lower, gc[:, None] - gc[None, :], float("-inf")))
    A = tl.where(strict, kk * beta[:, None] * decay, 0.0)
    attn = qk * decay

    cb = bh.to(tl.int64) * NT + i
    sq = r[:, None] * BT + r[None, :]
    tl.store(attn_ptr + cb * BT * BT + sq, attn.to(attn_ptr.dtype.element_ty))
    vb = vec_ptr + cb * 4 * BT
    tl.store(vb + r, gc)
    tl.store(vb + BT + r, beta)
    tl.store(vb + 2 * BT + r, rq)
    tl.store(vb + 3 * BT + r, rk)

    # (I + A)^-1 on 16x16 blocks. A goes through the (cache-hot) inv buffer, which is how its three non-zero 16x16
    # blocks A = [[A00, 0], [A10, A11]] are read back as separate tiles.
    ib = inv_ptr + cb * BT * BT
    tl.store(ib + sq, A)
    tl.debug_barrier()
    s16 = tl.arange(0, 16)
    q16 = s16[:, None] * BT + s16[None, :]
    A00 = tl.load(ib + q16)
    A10 = tl.load(ib + 16 * BT + q16)
    A11 = tl.load(ib + 16 * BT + 16 + q16)
    eye = (s16[:, None] == s16[None, :]).to(tl.float32)
    # forward substitution one row at a time (as in flash-linear-attention's solve_tril): X = inv - I,
    # X[i] = -A[i] - sum_j A[i, j] X[j]; rows 0 and 1 are already -A. The two 16x16 chains are interleaved.
    X00 = -A00
    X11 = -A11
    for row in range(2, 16):
        a0 = -tl.load(ib + row * BT + s16)
        a1 = -tl.load(ib + (16 + row) * BT + 16 + s16)
        a0 = a0 + tl.sum(a0[:, None] * X00, 0)
        a1 = a1 + tl.sum(a1[:, None] * X11, 0)
        X00 = tl.where(s16[:, None] == row, a0[None, :], X00)
        X11 = tl.where(s16[:, None] == row, a1[None, :], X11)
    inv00 = X00 + eye
    inv11 = X11 + eye
    inv10 = -tl.dot(inv11, tl.dot(A10, inv00, input_precision="ieee"), input_precision="ieee")
    tl.debug_barrier()
    tl.store(ib + q16, inv00)
    tl.store(ib + 16 + q16, tl.zeros([16, 16], dtype=tl.float32))
    tl.store(ib + 16 * BT + q16, inv10)
    tl.store(ib + 16 * BT + 16 + q16, inv11)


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
    tl.store(w_ptr + ob + otile, (-_mm(inv, k * (beta * eg)[:, None], LOWP)).to(ST))   # stored negated: see kernel 3
    tl.store(kd_ptr + ob + otile, (k * tl.exp(gc_last - gc)[:, None]).to(ST))
    q = tl.load(base + tile, mask=m2, other=0.0).to(tl.float32) * (rq * eg)[:, None]
    tl.store(qd_ptr + ob + otile, q.to(ST))
    if pd == 0:
        tl.store(cd_ptr + cb, tl.exp(gc_last))


@triton.jit
def _chunk_h_kernel(u_ptr, w_ptr, kd_ptr, cd_ptr, h_ptr, vn_ptr, S_ptr, NT,
                    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr):
    """Sequential over chunks: stores each chunk's starting state h_i and vn_i = u_i - w_i h_i, then advances
    S = e^(gc_last) S + kd^T vn. Both updates are single accumulating fp16 tensor-core matmuls (tl.dot with acc=):
    kernel 2 stores w negated, so vn = u + (-w) S needs no separate subtraction. Only what the recurrence needs is
    inside the loop; o is computed afterwards.
    The next chunk's w, kd, u and decay are loaded at the top of each step, so their memory latency overlaps this
    step's matmuls instead of stalling the dependent chain (~2% overall). Computing o here as well, from the state
    still in registers, removes the h_i round trip but measured 32-41% slower (more live tiles, and the o matmuls
    land on the sequential critical path), so o stays a separate parallel kernel."""
    pid_v = tl.program_id(0)
    bh = tl.program_id(1)
    DH: tl.constexpr = D // 2
    r = tl.arange(0, BT)
    dh = tl.arange(0, DH)
    dv = pid_v * BV + tl.arange(0, BV)
    tv = r[:, None] * D + dv[None, :]                  # int32 tile offsets, loop invariant
    hb = bh.to(tl.int64) * NT
    HT = h_ptr.dtype.element_ty
    cd = tl.load(cd_ptr + hb)
    tk = r[:, None] * D + dh[None, :]
    th = dh[:, None] * D + dv[None, :]
    S0 = tl.zeros([DH, BV], dtype=tl.float32)      # state rows (key dims) 0..63
    S1 = tl.zeros([DH, BV], dtype=tl.float32)      # state rows 64..127
    cb = hb * BT * D
    w0 = tl.load(w_ptr + cb + tk)
    w1 = tl.load(w_ptr + cb + DH + tk)
    kd0 = tl.load(kd_ptr + cb + tk)
    kd1 = tl.load(kd_ptr + cb + DH + tk)
    u = tl.load(u_ptr + cb + tv)
    for i in range(NT):
        cb = (hb + i) * BT * D
        hc = (hb + i) * D * D
        nx = hb + tl.minimum(i + 1, NT - 1)
        nb = nx * BT * D
        w0n = tl.load(w_ptr + nb + tk)
        w1n = tl.load(w_ptr + nb + DH + tk)
        kd0n = tl.load(kd_ptr + nb + tk)
        kd1n = tl.load(kd_ptr + nb + DH + tk)
        un = tl.load(u_ptr + nb + tv)
        cdn = tl.load(cd_ptr + nx)
        S0h = S0.to(HT)
        S1h = S1.to(HT)
        tl.store(h_ptr + hc + th, S0h)
        tl.store(h_ptr + hc + DH * D + th, S1h)
        vh = tl.dot(w1, S1h, acc=tl.dot(w0, S0h, acc=u.to(tl.float32))).to(HT)
        tl.store(vn_ptr + cb + tv, vh)
        S0 = tl.dot(tl.trans(kd0), vh, acc=S0 * cd)
        S1 = tl.dot(tl.trans(kd1), vh, acc=S1 * cd)
        w0 = w0n
        w1 = w1n
        kd0 = kd0n
        kd1 = kd1n
        u = un
        cd = cdn
    sb = S_ptr + bh.to(tl.int64) * D * D
    tl.store(sb + th, S0)
    tl.store(sb + DH * D + th, S1)


@triton.jit
def _chunk_o_kernel(qd_ptr, attn_ptr, h_ptr, vn_ptr, o_ptr, T, NT,
                    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr, LOWP: tl.constexpr,
                    NV: tl.constexpr):
    """Parallel over chunks: o_i = qd_i h_i + attn_i vn_i. Each program covers NV consecutive BV-wide value slices,
    loading the chunk's qd and attn tiles once for all of them."""
    i = tl.program_id(0)
    bh = tl.program_id(1)
    pid_v = tl.program_id(2)
    bi = bh // H
    h = bh % H
    DH: tl.constexpr = D // 2
    r = tl.arange(0, BT)
    dh = tl.arange(0, DH)
    cbi = bh.to(tl.int64) * NT + i
    cb = cbi * BT * D
    hc = cbi * D * D
    qd0 = tl.load(qd_ptr + cb + r[:, None] * D + dh[None, :])
    qd1 = tl.load(qd_ptr + cb + DH + r[:, None] * D + dh[None, :])
    at = tl.load(attn_ptr + cbi * BT * BT + r[:, None] * BT + r[None, :])
    t = i * BT + r
    ob = o_ptr + (bi.to(tl.int64) * T * H + h) * D
    for j in range(NV):
        dv = (pid_v * NV + j) * BV + tl.arange(0, BV)
        h0 = tl.load(h_ptr + hc + dh[:, None] * D + dv[None, :])
        h1 = tl.load(h_ptr + hc + DH * D + dh[:, None] * D + dv[None, :])
        vn = tl.load(vn_ptr + cb + r[:, None] * D + dv[None, :])
        o = _mm(qd0, h0, LOWP) + _mm(qd1, h1, LOWP) + _mm(at, vn, LOWP)
        tl.store(ob + (t * H * D)[:, None] + dv[None, :], o.to(o_ptr.dtype.element_ty), mask=(t < T)[:, None])


@triton.jit
def _chunk_o2_kernel(qd_ptr, attn_ptr, h_ptr, vn_ptr, o_ptr, T, NT,
                     H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr, BK: tl.constexpr):
    """o_i[:, slice] = sum over BK-wide key blocks of qd_i[:, kb] h_i[kb, slice], + attn_i vn_i[:, slice]: one fp32
    accumulator tile, small operand tiles (no spills)."""
    i = tl.program_id(0)
    bh = tl.program_id(1)
    pid_v = tl.program_id(2)
    bi = bh // H
    h = bh % H
    r = tl.arange(0, BT)
    kk = tl.arange(0, BK)
    dv = pid_v * BV + tl.arange(0, BV)
    cbi = bh.to(tl.int64) * NT + i
    qp = qd_ptr + cbi * BT * D
    hp = h_ptr + cbi * D * D
    acc = tl.zeros([BT, BV], dtype=tl.float32)
    for k0 in range(0, D, BK):
        qd = tl.load(qp + r[:, None] * D + (k0 + kk)[None, :])
        hh = tl.load(hp + (k0 + kk)[:, None] * D + dv[None, :])
        acc = tl.dot(qd, hh, acc=acc)
    at = tl.load(attn_ptr + cbi * BT * BT + r[:, None] * BT + r[None, :])
    vn = tl.load(vn_ptr + cbi * BT * D + r[:, None] * D + dv[None, :])
    acc = tl.dot(at, vn, acc=acc)
    t = i * BT + r
    ob = o_ptr + (bi.to(tl.int64) * T * H + h) * D
    tl.store(ob + (t * H * D)[:, None] + dv[None, :], acc.to(o_ptr.dtype.element_ty), mask=(t < T)[:, None])


def _prep(qkv, a, b, A_log, dt_bias, lowp=LOWP, aw=A_WARPS, uw=UW_WARPS, info=None):
    B, T, C = qkv.shape
    H = A_log.numel()
    D = C // (3 * H)
    NT = triton.cdiv(T, BT)
    dev = qkv.device
    assert qkv.is_contiguous() and a.stride(2) == 1 and b.stride(2) == 1
    sd = torch.float16 if lowp else torch.float32
    inv = torch.empty(B * H, NT, BT, BT, dtype=torch.float32, device=dev)
    attn = torch.empty(B * H, NT, BT, BT, dtype=sd, device=dev)
    vec = torch.empty(B * H, NT, 4, BT, dtype=torch.float32, device=dev)
    k1 = _chunk_a_kernel[(NT, B * H)](qkv, a, b, A_log, dt_bias, inv, attn, vec, T, NT, D ** -0.5,
                                      a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                                      H=H, D=D, BT=BT, BK=BK, GRAM=GRAM, num_warps=aw, num_stages=1)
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
                                           H=H, D=D, BT=BT, BV=bv, num_warps=sw, num_stages=1)
    o = torch.empty(B, T, H, D, dtype=qkv.dtype, device=qkv.device)
    if O_IMPL == 2:
        k2 = _chunk_o2_kernel[(NT, B * H, D // O2_BV)](qd, attn, hst, vn, o, T, NT, H=H, D=D, BT=BT, BV=O2_BV,
                                                       BK=O2_BK, num_warps=O2_WARPS, num_stages=1)
    else:
        k2 = _chunk_o_kernel[(NT, B * H, D // (bvo * O_NV))](qd, attn, hst, vn, o, T, NT, H=H, D=D, BT=BT, BV=bvo,
                                                             LOWP=lowp, NV=O_NV, num_warps=ow, num_stages=1)
    if info is not None:
        info["h"] = (k1.n_regs, k1.n_spills)
        info["o"] = (k2.n_regs, k2.n_spills)
    return o, state


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    # module constants are read at call time (not bound as defaults) so tools/ab_prefill.py can override them
    parts = _prep(qkv, a, b, A_log, dt_bias, LOWP, A_WARPS, UW_WARPS)
    return _scan(qkv, A_log.numel(), parts, LOWP, BV, SCAN_WARPS, None, BVO, O_WARPS)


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
