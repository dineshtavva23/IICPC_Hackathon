"""Causal depthwise convolution (width K = 4) + SiLU, prefill and decode, in Triton.

conv1d_prefill: one program per (block of BC channels, block of BT time steps, sequence). Channels are the
contiguous dimension, so every load and store is a coalesced row segment; the K shifted input rows of a tile
overlap and are mostly served from L1/L2. The last time block also writes conv_state (the last K inputs,
zero-padded when T < K), so the whole op is a single launch.

conv1d_decode: one program per (block of BC channels, sequence). The state is [C, K] per sequence, so a channel's K
taps are contiguous: the shifted window (old taps 1..K-1, then x) is read as one [BC, K] tile, dotted with the
weights, and written back as one tile (vector accesses instead of K strided scalar ones), then SiLU. fp32 math.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _conv_prefill_kernel(x_ptr, w_ptr, y_ptr, state_ptr, T, C, sxb, sxt,
                         K: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_t = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    c = pid_c * BC + tl.arange(0, BC)
    t = pid_t * BT + tl.arange(0, BT)
    cmask = c < C
    xb = x_ptr + b * sxb                               # x may be a strided view (row stride sxt)
    acc = tl.zeros([BT, BC], dtype=tl.float32)
    for j in tl.static_range(K):
        w = tl.load(w_ptr + c * K + j, mask=cmask, other=0.0).to(tl.float32)
        ts = t - (K - 1) + j
        m = ((ts >= 0) & (ts < T))[:, None] & cmask[None, :]
        xv = tl.load(xb + ts[:, None] * sxt + c[None, :], mask=m, other=0.0).to(tl.float32)
        acc += xv * w[None, :]
    y = acc / (1.0 + tl.exp(-acc))
    om = (t < T)[:, None] & cmask[None, :]
    tl.store(y_ptr + b * T * C + t[:, None] * C + c[None, :], y.to(y_ptr.dtype.element_ty), mask=om)
    if pid_t == tl.num_programs(1) - 1:
        sb = state_ptr + b * C * K
        for j in tl.static_range(K):
            src = T - K + j
            v = tl.load(xb + src * sxt + c, mask=cmask & (src >= 0), other=0.0)
            tl.store(sb + c * K + j, v, mask=cmask)


@triton.jit
def _conv_decode_kernel(x_ptr, state_ptr, w_ptr, y_ptr, C, sxb, K: tl.constexpr, BC: tl.constexpr):
    c = tl.program_id(0) * BC + tl.arange(0, BC)
    b = tl.program_id(1).to(tl.int64)
    j = tl.arange(0, K)
    mask = c < C
    m2 = mask[:, None]
    tile = c[:, None] * K + j[None, :]                 # each channel's K taps are contiguous: one vector access
    st = state_ptr + b * C * K
    # shifted window: new[j] = old[j + 1] for j < K - 1, new[K - 1] = x
    new = tl.load(st + tile + 1, mask=m2 & (j[None, :] < K - 1), other=0.0)
    x = tl.load(x_ptr + b * sxb + c, mask=mask, other=0.0)
    new = tl.where(j[None, :] == K - 1, x[:, None], new)
    w = tl.load(w_ptr + tile, mask=m2, other=0.0).to(tl.float32)
    acc = tl.sum(new.to(tl.float32) * w, axis=1)
    tl.debug_barrier()                                 # every old tap is read before any is overwritten
    tl.store(st + tile, new, mask=m2)
    y = acc / (1.0 + tl.exp(-acc))
    tl.store(y_ptr + b * C + c, y.to(y_ptr.dtype.element_ty), mask=mask)


def conv1d_prefill(x, weight):
    B, T, C = x.shape
    K = weight.shape[1]
    assert x.stride(2) == 1                            # rows may be strided (a slice of a wider projection output)
    y = torch.empty(B, T, C, dtype=x.dtype, device=x.device)
    state = torch.empty(B, C, K, dtype=x.dtype, device=x.device)
    BT, BC = 32, 128
    grid = (triton.cdiv(C, BC), triton.cdiv(T, BT), B)
    _conv_prefill_kernel[grid](x, weight, y, state, T, C, x.stride(0), x.stride(1), K=K, BT=BT, BC=BC, num_warps=4)
    return y, state


DEC_BC = 128
DEC_WARPS = 1


def conv1d_decode(x, conv_state, weight, bc=None, warps=None):
    B, C = x.shape
    K = weight.shape[1]
    assert x.stride(1) == 1
    y = torch.empty(B, C, dtype=x.dtype, device=x.device)
    bc, warps = bc or DEC_BC, warps or DEC_WARPS
    _conv_decode_kernel[(triton.cdiv(C, bc), B)](x, conv_state, weight, y, C, x.stride(0), K=K, BC=bc,
                                                    num_warps=warps)
    return y
