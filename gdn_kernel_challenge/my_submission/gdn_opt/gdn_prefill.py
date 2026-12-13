"""Gated DeltaNet prefill: the chunkwise (WY / UT-transform) algorithm in three Triton kernels.

The sequence is cut into chunks of BT = 32 tokens (the tail is zero-padded: k = v = q = 0, g = 0, beta = 0, which
contributes nothing, exactly like the reference).

Kernel 1, _chunk_a (parallel over every chunk of every head): from q, k, a, b it computes the l2 norms of q and k,
g, beta and the in-chunk cumulative log-decay gc, then
    decay[i,j] = exp(gc_i - gc_j) for j <= i
    A          = beta_i (k_i . k_j) decay[i,j]          strictly lower triangular
    attn       = (q_i . k_j) decay[i,j]                 lower triangular incl. diagonal
    (I + A)^-1 blockwise (the idea of flash-linear-attention's solve_tril): split A into its two 16x16 diagonal
               blocks Ad and the off-diagonal block Ao; invert I + Ad with the iteration X <- I - Ad X (16x16 blocks
               are nilpotent of order 16, so 15 steps are exact, and row by row it performs the same operations as
               forward substitution, so it is equally stable), then merge: inv = X - X Ao X.
               (A power-series product (I - A)(I + A^2)(I + A^4)... is exact in theory but its terms grow like
               binomial coefficients on real activations and cancel catastrophically in fp32.)
It stores inv, attn and the per-token vectors gc, beta, 1/|q|, 1/|k|.

Kernel 2, _chunk_uw (parallel over chunks, heads and 64-wide halves of the head dimension):
    u = inv (beta v),   w = inv (beta k e^gc),   qd = q e^gc,   kd = k e^(gc_last - gc)
Splitting this out of kernel 1 keeps each kernel's live tiles small enough to avoid register spills.

Kernel 3, _chunk_scan (parallel over heads and BV-wide slices of the value dimension, sequential over chunks): keeps
its [128, BV] slice of the state S in registers for the whole sequence and per chunk does
    vn = u - w S,   o = qd S + attn vn,   S = e^(gc_last) S + kd^T vn
writing o in bf16 and the final S in fp32.

Precision: k k^T and the inverse use INV_MODE: 0 = fp32 FMA matmuls (IEEE), 1 = "split fp16": each fp32 operand is
split into an fp16 high part and an fp16 low part and a b ~ a_hi b_hi + a_hi b_lo + a_lo b_hi, three tensor-core
matmuls with ~22-bit accuracy (the same idea as 3xTF32 on Ampere), 2 = plain fp16 inputs. With LOWP=True every other
matmul takes fp16 inputs and accumulates in fp32 (the T4 has fp16 tensor cores but no fp32/tf32 ones), and the
scratch tensors are fp16; the state S itself always stays fp32. On T4, Triton runs fp32 matmuls on FMA units and
keeps whole operand rows in registers, which spills; the tensor-core paths stage operands through shared memory.

Addressing: per-program bases are int64 scalars, per-element tile offsets are int32 (fewer registers).
"""
import torch
import triton
import triton.language as tl

BT = 32         # chunk length; the algorithm is exact for any chunk length (the blockwise inverse assumes BT = 32)
LOWP = True     # fp16-input / fp32-accumulate matmuls outside the inverse
INV_MODE = 1    # k k^T and inverse matmuls: 0 fp32 FMA, 1 split fp16 (3 tensor-core passes), 2 plain fp16
BV = 16         # value-dimension slice per scan program
A_WARPS = 4
UW_WARPS = 4
SCAN_WARPS = 8


@triton.jit
def _mm(a, b, LOWP: tl.constexpr):
    if LOWP:
        return tl.dot(a.to(tl.float16), b.to(tl.float16), out_dtype=tl.float32)
    else:
        return tl.dot(a, b, input_precision="ieee")


@triton.jit
def _mmx(a, b, MODE: tl.constexpr):
    if MODE == 0:
        return tl.dot(a, b, input_precision="ieee")
    elif MODE == 1:
        a_hi = a.to(tl.float16)
        b_hi = b.to(tl.float16)
        a_lo = (a - a_hi.to(tl.float32)).to(tl.float16)
        b_lo = (b - b_hi.to(tl.float32)).to(tl.float16)
        acc = tl.dot(a_hi, b_lo, out_dtype=tl.float32)
        acc = tl.dot(a_lo, b_hi, acc, out_dtype=tl.float32)
        return tl.dot(a_hi, b_hi, acc, out_dtype=tl.float32)
    else:
        return tl.dot(a.to(tl.float16), b.to(tl.float16), out_dtype=tl.float32)


@triton.jit
def _chunk_a_kernel(qkv_ptr, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr, inv_ptr, attn_ptr, vec_ptr,
                    T, NT, scale, H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, LOWP: tl.constexpr,
                    MODE: tl.constexpr):
    i = tl.program_id(0)
    bh = tl.program_id(1)
    bi = bh // H
    h = bh % H
    C: tl.constexpr = 3 * H * D
    DH: tl.constexpr = D // 2          # 64-wide halves: fp32 dot operands of 32x128 would crowd shared memory
    r = tl.arange(0, BT)
    dh = tl.arange(0, DH)
    t = i * BT + r
    tm = t < T
    m2 = tm[:, None]

    base = qkv_ptr + bi.to(tl.int64) * T * C + h * D
    tile = (t * C)[:, None] + dh[None, :]
    q0 = tl.load(base + tile, mask=m2, other=0.0).to(tl.float32)
    q1 = tl.load(base + DH + tile, mask=m2, other=0.0).to(tl.float32)
    k0 = tl.load(base + H * D + tile, mask=m2, other=0.0).to(tl.float32)
    k1 = tl.load(base + H * D + DH + tile, mask=m2, other=0.0).to(tl.float32)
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

    lower = r[:, None] >= r[None, :]
    strict = r[:, None] > r[None, :]
    decay = tl.exp(tl.where(lower, gc[:, None] - gc[None, :], float("-inf")))
    kk = _mmx(k0, tl.trans(k0), MODE) + _mmx(k1, tl.trans(k1), MODE)
    qk = _mm(q0, tl.trans(k0), LOWP) + _mm(q1, tl.trans(k1), LOWP)
    A = tl.where(strict, kk * beta[:, None] * decay, 0.0)
    attn = qk * decay

    eye = (r[:, None] == r[None, :]).to(tl.float32)
    blk = (r[:, None] // 16) == (r[None, :] // 16)
    Ad = tl.where(blk, A, 0.0)                         # the two 16x16 diagonal blocks
    Ao = A - Ad                                        # the lower-left 16x16 block
    inv = eye
    for _ in range(15):                                # after step n, local rows <= n of each block are final
        inv = eye - _mmx(Ad, inv, MODE)
    inv = inv - _mmx(inv, _mmx(Ao, inv, MODE), MODE)

    cb = bh.to(tl.int64) * NT + i
    sq = r[:, None] * BT + r[None, :]
    tl.store(inv_ptr + cb * BT * BT + sq, inv)
    tl.store(attn_ptr + cb * BT * BT + sq, attn.to(attn_ptr.dtype.element_ty))
    vb = vec_ptr + cb * 4 * BT
    tl.store(vb + r, gc)
    tl.store(vb + BT + r, beta)
    tl.store(vb + 2 * BT + r, rq)
    tl.store(vb + 3 * BT + r, rk)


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
def _chunk_scan_kernel(u_ptr, w_ptr, qd_ptr, kd_ptr, attn_ptr, cd_ptr, o_ptr, S_ptr, T, NT,
                       H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
                       LOWP: tl.constexpr):
    pid_v = tl.program_id(0)
    bh = tl.program_id(1)
    bi = bh // H
    h = bh % H
    DH: tl.constexpr = D // 2
    r = tl.arange(0, BT)
    dh = tl.arange(0, DH)
    dv = pid_v * BV + tl.arange(0, BV)
    tk = r[:, None] * D + dh[None, :]                  # int32 tile offsets, loop invariant
    tv = r[:, None] * D + dv[None, :]
    ta = r[:, None] * BT + r[None, :]
    hb = bh.to(tl.int64) * NT
    ob = o_ptr + (bi.to(tl.int64) * T * H + h) * D
    S0 = tl.zeros([DH, BV], dtype=tl.float32)          # state rows (key dims) 0..63
    S1 = tl.zeros([DH, BV], dtype=tl.float32)          # state rows 64..127
    for i in range(NT):
        cb = (hb + i) * BT * D
        w0 = tl.load(w_ptr + cb + tk)
        w1 = tl.load(w_ptr + cb + DH + tk)
        u = tl.load(u_ptr + cb + tv).to(tl.float32)
        vn = u - _mm(w0, S0, LOWP) - _mm(w1, S1, LOWP)
        qd0 = tl.load(qd_ptr + cb + tk)
        qd1 = tl.load(qd_ptr + cb + DH + tk)
        at = tl.load(attn_ptr + (hb + i) * BT * BT + ta)
        o = _mm(qd0, S0, LOWP) + _mm(qd1, S1, LOWP) + _mm(at, vn, LOWP)
        kd0 = tl.load(kd_ptr + cb + tk)
        kd1 = tl.load(kd_ptr + cb + DH + tk)
        cd = tl.load(cd_ptr + hb + i)
        S0 = S0 * cd + _mm(tl.trans(kd0), vn, LOWP)
        S1 = S1 * cd + _mm(tl.trans(kd1), vn, LOWP)
        t = i * BT + r
        tl.store(ob + (t * H * D)[:, None] + dv[None, :], o.to(o_ptr.dtype.element_ty), mask=(t < T)[:, None])
    sb = S_ptr + bh.to(tl.int64) * D * D
    tl.store(sb + dh[:, None] * D + dv[None, :], S0)
    tl.store(sb + (DH + dh)[:, None] * D + dv[None, :], S1)


def _prep(qkv, a, b, A_log, dt_bias, lowp=LOWP, aw=A_WARPS, uw=UW_WARPS, info=None, mode=INV_MODE):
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
                                      H=H, D=D, BT=BT, LOWP=lowp, MODE=mode, num_warps=aw,
                                      num_stages=1)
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


def _scan(qkv, H, parts, lowp=LOWP, bv=BV, sw=SCAN_WARPS, info=None):
    B, T, C = qkv.shape
    D = C // (3 * H)
    NT = triton.cdiv(T, BT)
    o = torch.empty(B, T, H, D, dtype=qkv.dtype, device=qkv.device)
    state = torch.empty(B, H, D, D, dtype=torch.float32, device=qkv.device)
    k = _chunk_scan_kernel[(D // bv, B * H)](*parts, o, state, T, NT,
                                             H=H, D=D, BT=BT, BV=bv, LOWP=lowp, num_warps=sw, num_stages=1)
    if info is not None:
        info["scan"] = (k.n_regs, k.n_spills)
    return o, state


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    return _scan(qkv, A_log.numel(), _prep(qkv, a, b, A_log, dt_bias))


def run(qkv, a, b, A_log, dt_bias, lowp=LOWP, bv=BV, aw=A_WARPS, uw=UW_WARPS, sw=SCAN_WARPS, info=None,
        mode=INV_MODE):
    """gdn_prefill with explicit settings, for tools/bench_prefill.py."""
    parts = _prep(qkv, a, b, A_log, dt_bias, lowp, aw, uw, info, mode)
    return _scan(qkv, A_log.numel(), parts, lowp, bv, sw, info)


def profile_parts(qkv, a, b, A_log, dt_bias, timer, lowp=LOWP, bv=BV, aw=A_WARPS, uw=UW_WARPS, sw=SCAN_WARPS,
                  mode=INV_MODE):
    """Per-stage times, for tools/bench_prefill.py."""
    parts = _prep(qkv, a, b, A_log, dt_bias, lowp, aw, uw, None, mode)
    return {"prep": timer(lambda: _prep(qkv, a, b, A_log, dt_bias, lowp, aw, uw, None, mode)),
            "scan": timer(lambda: _scan(qkv, A_log.numel(), parts, lowp, bv, sw))}
