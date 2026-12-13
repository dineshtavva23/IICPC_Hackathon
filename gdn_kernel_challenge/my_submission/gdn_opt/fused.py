"""Small fused kernels for the backbone.

add_rmsnorm: h += x (fp32 residual stream, in place), then y = h / rms(h) * w1 in the compute dtype; one pass over
             the row instead of the ~8 separate PyTorch ops of add + zero-centred RMSNorm (w1 = 1 + weight).
silu_mul:    y = silu(gate) * up from the fused [gate | up] projection output, computed in fp32, one rounding.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _add_rmsnorm_kernel(h_ptr, x_ptr, w1_ptr, y_ptr, eps, D: tl.constexpr, HAS_X: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, D)
    h = tl.load(h_ptr + row * D + d).to(tl.float32)
    if HAS_X:
        h += tl.load(x_ptr + row * D + d).to(tl.float32)
        tl.store(h_ptr + row * D + d, h)
    rstd = tl.rsqrt(tl.sum(h * h, axis=0) / D + eps)
    tl.store(y_ptr + row * D + d, (h * rstd * tl.load(w1_ptr + d)).to(y_ptr.dtype.element_ty))


def add_rmsnorm(h, x, w1, eps, dtype):
    """h: [..., D] fp32 contiguous (updated in place to h + x when x is given); x: same shape, any float dtype."""
    D = h.shape[-1]
    y = torch.empty(h.shape, dtype=dtype, device=h.device)
    n = h.numel() // D
    _add_rmsnorm_kernel[(n,)](h, x if x is not None else h, w1, y, eps, D=D, HAS_X=x is not None,
                              num_warps=4 if D >= 1024 else 2)
    return y


@triton.jit
def _silu_mul_kernel(gu_ptr, y_ptr, I: tl.constexpr, BI: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BI + tl.arange(0, BI)
    m = c < I
    g = tl.load(gu_ptr + row * 2 * I + c, mask=m, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + row * 2 * I + I + c, mask=m, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * I + c, (g / (1.0 + tl.exp(-g)) * u).to(y_ptr.dtype.element_ty), mask=m)


def silu_mul(gu):
    """gu: [..., 2I] contiguous ([gate | up]) -> silu(gate) * up: [..., I]."""
    I = gu.shape[-1] // 2
    y = torch.empty(*gu.shape[:-1], I, dtype=gu.dtype, device=gu.device)
    n = gu.numel() // (2 * I)
    BI = 1024
    _silu_mul_kernel[(n, triton.cdiv(I, BI))](gu, y, I=I, BI=BI, num_warps=4)
    return y
