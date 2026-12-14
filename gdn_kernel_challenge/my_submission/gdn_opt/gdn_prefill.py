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

Kernel 4, _chunk_o (parallel over chunks, heads and value slices): o = qd h_i + attn vn, written in the input dtype.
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

BT = 32         # chunk length; the algorithm is exact for any chunk length (the blockwise inverse assumes BT = 32)
LOWP = True     # fp16-input / fp32-accumulate matmuls outside the inverse
BK = 32         # column slice width for the Gram matrices in kernel 1
BV = 32         # value-dimension slice per state-pass program
A_WARPS = 4
UW_WARPS = 4
SCAN_WARPS = 8   # h kernel
BVO = 32
O_WARPS = 8      # 4 warps spill registers in the fp16 output matmuls on sm_75
H_PREFETCH = 1   # state pass: load chunk i+1's inputs while chunk i computes
UW_BD = 64       # head-dimension slice per u/w program


@triton.jit
def _mm(a, b, LOWP: tl.constexpr):
    if LOWP:
        return tl.dot(a.to(tl.float16), b.to(tl.float16), out_dtype=tl.float32)
    else:
        return tl.dot(a, b, input_precision="ieee")


@triton.jit
def _chunk_a_kernel(qkv_ptr, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr, inv_ptr, attn_ptr, vec_ptr,
                    T, NT, scale, H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr):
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
        kk += tl.dot(ks, tl.trans(ks), input_precision="ieee")
        qk += tl.dot(qs, tl.trans(ks), input_precision="ieee")

    ab = (bi * T + t) * H + h
    x = tl.load(a_ptr + ab, mask=tm, other=0.0).to(tl.float32) + tl.load(dt_bias_ptr + h)
    softplus = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    g = tl.where(tm, -tl.exp(tl.load(A_log_ptr + h)) * softplus, 0.0)
    beta = tl.where(tm, 1.0 / (1.0 + tl.exp(-tl.load(b_ptr + ab, mask=tm, other=0.0).to(tl.float32))), 0.0)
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
    if BT == 32:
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
    else:
        # BT = 16 * NB: the NB diagonal 16x16 blocks are solved together as one [NB, 16, 16] tile by the same
        # row-by-row substitution, then the off-diagonal blocks row by row (j ascending, so a slot is overwritten
        # only after its A block was last read): inv_ij = -inv_ii sum_{k=j..i-1} A_ik inv_kj.
        NB: tl.constexpr = BT // 16
        bo = tl.arange(0, NB) * (16 * BT + 16)         # offset of diagonal block b
        o3 = bo[:, None, None] + s16[None, :, None] * BT + s16[None, None, :]
        X = -tl.load(ib + o3)
        for row in range(2, 16):
            av = -tl.load(ib + bo[:, None] + row * BT + s16[None, :])
            av = av + tl.sum(av[:, :, None] * X, 1)
            X = tl.where(s16[None, :, None] == row, av[:, None, :], X)
        eye3 = (s16[None, :, None] == s16[None, None, :]).to(tl.float32)
        tl.debug_barrier()
        tl.store(ib + o3, X + eye3)
        z16 = tl.zeros([16, 16], dtype=tl.float32)
        for bi_ in tl.static_range(NB):
            for bj in tl.static_range(bi_ + 1, NB):
                tl.store(ib + bi_ * 16 * BT + bj * 16 + q16, z16)
        tl.debug_barrier()
        for bi_ in tl.static_range(1, NB):
            inv_ii = tl.load(ib + bi_ * 16 * BT + bi_ * 16 + q16)
            for bj in tl.static_range(0, bi_):
                acc = tl.zeros([16, 16], dtype=tl.float32)
                for bk in tl.static_range(bj, bi_):
                    acc += tl.dot(tl.load(ib + bi_ * 16 * BT + bk * 16 + q16),
                                  tl.load(ib + bk * 16 * BT + bj * 16 + q16), input_precision="ieee")
                res = -tl.dot(inv_ii, acc, input_precision="ieee")
                tl.debug_barrier()
                tl.store(ib + bi_ * 16 * BT + bj * 16 + q16, res)
                tl.debug_barrier()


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
                    H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr, LOWP: tl.constexpr,
                    PREFETCH: tl.constexpr):
    """Sequential over chunks: stores each chunk's starting state h_i and vn_i = u_i - w_i h_i, then advances
    S = e^(gc_last) S + kd^T vn. Only what the recurrence needs is inside the loop; o is computed afterwards.
    With PREFETCH the next chunk's w, kd, u and decay are loaded at the top of each step, so their memory latency
    overlaps this step's matmuls instead of stalling the dependent chain (~2% overall at BT = 32; at BT = 64 the
    doubled tiles no longer fit in registers). Computing o here as well, from the state still in registers,
    removes the h_i round trip but measured 32-41% slower (more live tiles, and the o matmuls land on the
    sequential critical path), so o stays a separate parallel kernel."""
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
    if PREFETCH:
        cb = hb * BT * D
        w0 = tl.load(w_ptr + cb + tk)
        w1 = tl.load(w_ptr + cb + DH + tk)
        kd0 = tl.load(kd_ptr + cb + tk)
        kd1 = tl.load(kd_ptr + cb + DH + tk)
        u = tl.load(u_ptr + cb + tv)
        cd = tl.load(cd_ptr + hb)
        for i in range(NT):
            cb = (hb + i) * BT * D
            hc = (hb + i) * D * D
            nx = hb + tl.minimum(i + 1, NT - 1)        # the last step reloads its own chunk: in bounds, unused
            nb = nx * BT * D
            w0n = tl.load(w_ptr + nb + tk)
            w1n = tl.load(w_ptr + nb + DH + tk)
            kd0n = tl.load(kd_ptr + nb + tk)
            kd1n = tl.load(kd_ptr + nb + DH + tk)
            un = tl.load(u_ptr + nb + tv)
            cdn = tl.load(cd_ptr + nx)
            tl.store(h_ptr + hc + th, S0.to(HT))
            tl.store(h_ptr + hc + DH * D + th, S1.to(HT))
            vn = u.to(tl.float32) - _mm(w0, S0, LOWP) - _mm(w1, S1, LOWP)
            tl.store(vn_ptr + cb + tv, vn.to(HT))
            S0 = S0 * cd + _mm(tl.trans(kd0), vn, LOWP)
            S1 = S1 * cd + _mm(tl.trans(kd1), vn, LOWP)
            w0 = w0n
            w1 = w1n
            kd0 = kd0n
            kd1 = kd1n
            u = un
            cd = cdn
    else:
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
    BD = UW_BD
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
                                           H=H, D=D, BT=BT, BV=bv, LOWP=lowp, PREFETCH=H_PREFETCH,
                                           num_warps=sw, num_stages=1)
    o = torch.empty(B, T, H, D, dtype=qkv.dtype, device=qkv.device)
    k2 = _chunk_o_kernel[(NT, B * H, D // bvo)](qd, attn, hst, vn, o, T, NT,
                                                H=H, D=D, BT=BT, BV=bvo, LOWP=lowp, num_warps=ow, num_stages=1)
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
