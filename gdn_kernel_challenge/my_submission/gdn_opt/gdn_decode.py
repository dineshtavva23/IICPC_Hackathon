"""One Gated DeltaNet decode step in Triton, fused into a single pass over the fp32 state.

Per (sequence b, head h) the state S is 128 x 128 fp32 (64 KB): the step is memory-bound, so the goal is to read
and write S exactly once. One program owns a [128 key, BV value] column slice of S:
    q, k  <- l2-normalized (q also scaled by 1/sqrt(128)); every program of a head recomputes these (256 values)
    g     =  -exp(A_log) * softplus(a + dt_bias),   beta = sigmoid(b)
    S     =  exp(g) * S                         decay
    kv    =  S^T k   (reduce over keys)         what the state predicts for v
    S    +=  k (beta (v - kv))^T                delta-rule update
    o     =  S^T q                              from the updated state
All math is fp32, like the reference; only o is rounded to bf16. The state is read and written in whatever dtype
it is stored in (fp32 for the kernel API; the backbone keeps it in fp16 to halve the memory traffic). Value columns are independent, so slicing over
them needs no communication between programs.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _gdn_decode_kernel(qkv_ptr, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr, S_ptr, o_ptr, scale, sq, sa, sb,
                       H: tl.constexpr, D: tl.constexpr, BV: tl.constexpr):
    pid_v = tl.program_id(0)
    bh = tl.program_id(1)
    bi = bh // H
    h = bh % H
    kd = tl.arange(0, D)
    vd = pid_v * BV + tl.arange(0, BV)

    row = qkv_ptr + bi.to(tl.int64) * sq                # row strides sq, sa, sb: inputs may be strided views
    q = tl.load(row + h * D + kd).to(tl.float32)
    k = tl.load(row + H * D + h * D + kd).to(tl.float32)
    v = tl.load(row + 2 * H * D + h * D + vd).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * scale
    k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)

    x = tl.load(a_ptr + bi * sa + h).to(tl.float32) + tl.load(dt_bias_ptr + h)
    softplus = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    g = -tl.exp(tl.load(A_log_ptr + h)) * softplus
    beta = 1.0 / (1.0 + tl.exp(-tl.load(b_ptr + bi * sb + h).to(tl.float32)))

    sp = S_ptr + bh.to(tl.int64) * D * D + kd[:, None] * D + vd[None, :]
    S = tl.load(sp).to(tl.float32) * tl.exp(g)
    kv = tl.sum(S * k[:, None], axis=0)
    delta = (v - kv) * beta
    S = S + k[:, None] * delta[None, :]
    o = tl.sum(S * q[:, None], axis=0)
    tl.store(sp, S.to(S_ptr.dtype.element_ty))
    tl.store(o_ptr + bh.to(tl.int64) * D + vd, o.to(o_ptr.dtype.element_ty))


def gdn_decode(qkv, a, b, A_log, dt_bias, state, bv=None, warps=None):
    B = qkv.shape[0]
    H = A_log.numel()
    D = qkv.shape[1] // (3 * H)
    o = torch.empty(B, H, D, dtype=qkv.dtype, device=qkv.device)
    big = B * H >= 256                       # small batches: narrower slices, more programs to fill the GPU
    BV = bv or (64 if big else 16)
    grid = (D // BV, B * H)
    assert qkv.stride(1) == 1 and a.stride(1) == 1 and b.stride(1) == 1
    _gdn_decode_kernel[grid](qkv, a, b, A_log, dt_bias, state, o, D ** -0.5, qkv.stride(0), a.stride(0), b.stride(0),
                             H=H, D=D, BV=BV,
                             num_warps=warps or (8 if big else 4))
    return o
