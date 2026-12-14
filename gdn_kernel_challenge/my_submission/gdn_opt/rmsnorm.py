"""Gated RMSNorm in Triton: y = weight * x / sqrt(mean(x^2) + eps) * silu(z), rows of D = 128.

One program normalizes BN rows: it loads a [BN, 128] tile of x and z (contiguous, fully coalesced), reduces
sum(x^2) per row in fp32, and writes bf16. A pure bandwidth kernel: 6 bytes moved per element.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _gated_rmsnorm_kernel(x_ptr, z_ptr, w_ptr, y_ptr, N, eps, D: tl.constexpr, BN: tl.constexpr):
    r = tl.program_id(0) * BN + tl.arange(0, BN)
    d = tl.arange(0, D)
    m = (r < N)[:, None]
    off = r.to(tl.int64)[:, None] * D + d[None, :]
    x = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
    z = tl.load(z_ptr + off, mask=m, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + d).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    y = x * rstd[:, None] * w[None, :] * (z / (1.0 + tl.exp(-z)))
    tl.store(y_ptr + off, y.to(y_ptr.dtype.element_ty), mask=m)


def gated_rmsnorm(x, z, weight, eps, bn=None, warps=None):
    N, D = x.shape
    y = torch.empty_like(x)
    bn, warps = bn or 16, warps or 4
    _gated_rmsnorm_kernel[(triton.cdiv(N, bn),)](x, z, weight, y, N, eps, D=D, BN=bn, num_warps=warps)
    return y
