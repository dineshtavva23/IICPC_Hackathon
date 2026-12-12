"""Causal depthwise convolution (width K = 4) + SiLU, prefill and decode, in Triton.

conv1d_prefill: one program per (block of BC channels, block of BT time steps, sequence). Channels are the
contiguous dimension, so every load and store is a coalesced row segment; the K shifted input rows of a tile
overlap and are mostly served from L1/L2. The last time block also writes conv_state (the last K inputs,
zero-padded when T < K), so the whole op is a single launch.

conv1d_decode: one program per (block of BC channels, sequence): shift the state left, append x, dot with the
weights, SiLU. Accumulation is fp32 throughout.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _conv_prefill_kernel(x_ptr, w_ptr, y_ptr, state_ptr, T, C,
                         K: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_t = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    c = pid_c * BC + tl.arange(0, BC)
    t = pid_t * BT + tl.arange(0, BT)
    cmask = c < C
    xb = x_ptr + b * T * C
    acc = tl.zeros([BT, BC], dtype=tl.float32)
    for j in tl.static_range(K):
        w = tl.load(w_ptr + c * K + j, mask=cmask, other=0.0).to(tl.float32)
        ts = t - (K - 1) + j
        m = ((ts >= 0) & (ts < T))[:, None] & cmask[None, :]
        xv = tl.load(xb + ts[:, None] * C + c[None, :], mask=m, other=0.0).to(tl.float32)
        acc += xv * w[None, :]
    y = acc / (1.0 + tl.exp(-acc))
    om = (t < T)[:, None] & cmask[None, :]
    tl.store(y_ptr + b * T * C + t[:, None] * C + c[None, :], y.to(y_ptr.dtype.element_ty), mask=om)
    if pid_t == tl.num_programs(1) - 1:
        sb = state_ptr + b * C * K
        for j in tl.static_range(K):
            src = T - K + j
            v = tl.load(xb + src * C + c, mask=cmask & (src >= 0), other=0.0)
            tl.store(sb + c * K + j, v, mask=cmask)


@triton.jit
def _conv_decode_kernel(x_ptr, state_ptr, w_ptr, y_ptr, C, K: tl.constexpr, BC: tl.constexpr):
    c = tl.program_id(0) * BC + tl.arange(0, BC)
    b = tl.program_id(1).to(tl.int64)
    mask = c < C
    st = state_ptr + b * C * K + c * K
    acc = tl.zeros([BC], dtype=tl.float32)
    for j in tl.static_range(K - 1):          # new state[j] = old state[j + 1]
        v = tl.load(st + j + 1, mask=mask)
        tl.store(st + j, v, mask=mask)
        acc += v.to(tl.float32) * tl.load(w_ptr + c * K + j, mask=mask).to(tl.float32)
    x = tl.load(x_ptr + b * C + c, mask=mask)
    tl.store(st + K - 1, x, mask=mask)
    acc += x.to(tl.float32) * tl.load(w_ptr + c * K + K - 1, mask=mask).to(tl.float32)
    y = acc / (1.0 + tl.exp(-acc))
    tl.store(y_ptr + b * C + c, y.to(y_ptr.dtype.element_ty), mask=mask)


def conv1d_prefill(x, weight):
    B, T, C = x.shape
    K = weight.shape[1]
    y = torch.empty_like(x)
    state = torch.empty(B, C, K, dtype=x.dtype, device=x.device)
    BT, BC = 32, 128
    grid = (triton.cdiv(C, BC), triton.cdiv(T, BT), B)
    _conv_prefill_kernel[grid](x, weight, y, state, T, C, K=K, BT=BT, BC=BC, num_warps=4)
    return y, state


def conv1d_decode(x, conv_state, weight):
    B, C = x.shape
    K = weight.shape[1]
    y = torch.empty_like(x)
    BC = 256
    _conv_decode_kernel[(triton.cdiv(C, BC), B)](x, conv_state, weight, y, C, K=K, BC=BC, num_warps=2)
    return y
