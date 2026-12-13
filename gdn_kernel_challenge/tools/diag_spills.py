"""Which construct of gdn_prefill's _chunk_a_kernel spills registers on sm_75?  (run from gdn_kernel_challenge/)

Compiles small kernels, each containing one piece of _chunk_a_kernel, and prints (registers, spills).
"""
import torch
import triton
import triton.language as tl

BT, DH = 32, 64


@triton.jit
def k_cumsum(x_ptr, y_ptr, BT: tl.constexpr):
    r = tl.arange(0, BT)
    tl.store(y_ptr + r, tl.cumsum(tl.load(x_ptr + r), axis=0))


@triton.jit
def k_cumsum_masked(x_ptr, y_ptr, BT: tl.constexpr):
    r = tl.arange(0, BT)
    g = tl.load(x_ptr + r)
    tl.store(y_ptr + r, tl.sum(tl.where(r[:, None] >= r[None, :], g[None, :], 0.0), axis=1))


@triton.jit
def k_decay(x_ptr, y_ptr, BT: tl.constexpr):
    r = tl.arange(0, BT)
    gc = tl.load(x_ptr + r)
    d = tl.exp(tl.where(r[:, None] >= r[None, :], gc[:, None] - gc[None, :], float("-inf")))
    tl.store(y_ptr + r[:, None] * BT + r[None, :], d)


@triton.jit
def k_norm_kk(k_ptr, y_ptr, BT: tl.constexpr, DH: tl.constexpr, F16: tl.constexpr):
    r = tl.arange(0, BT)
    dh = tl.arange(0, DH)
    k0 = tl.load(k_ptr + r[:, None] * 2 * DH + dh[None, :]).to(tl.float32)
    k1 = tl.load(k_ptr + r[:, None] * 2 * DH + DH + dh[None, :]).to(tl.float32)
    rk = tl.rsqrt(tl.sum(k0 * k0, axis=1) + tl.sum(k1 * k1, axis=1) + 1e-6)
    k0 = k0 * rk[:, None]
    k1 = k1 * rk[:, None]
    if F16:
        kk = (tl.dot(k0.to(tl.float16), tl.trans(k0.to(tl.float16)), out_dtype=tl.float32)
              + tl.dot(k1.to(tl.float16), tl.trans(k1.to(tl.float16)), out_dtype=tl.float32))
    else:
        kk = tl.dot(k0, tl.trans(k0), input_precision="ieee") + tl.dot(k1, tl.trans(k1), input_precision="ieee")
    tl.store(y_ptr + r[:, None] * BT + r[None, :], kk)


@triton.jit
def k_inv_loop(a_ptr, y_ptr, BT: tl.constexpr, F16: tl.constexpr):
    r = tl.arange(0, BT)
    A = tl.load(a_ptr + r[:, None] * BT + r[None, :])
    eye = (r[:, None] == r[None, :]).to(tl.float32)
    inv = eye
    for _ in range(15):
        if F16:
            inv = eye - tl.dot(A.to(tl.float16), inv.to(tl.float16), out_dtype=tl.float32)
        else:
            inv = eye - tl.dot(A, inv, input_precision="ieee")
    tl.store(y_ptr + r[:, None] * BT + r[None, :], inv)


@triton.jit
def k_inv_unrolled(a_ptr, y_ptr, BT: tl.constexpr, F16: tl.constexpr):
    r = tl.arange(0, BT)
    A = tl.load(a_ptr + r[:, None] * BT + r[None, :])
    eye = (r[:, None] == r[None, :]).to(tl.float32)
    inv = eye
    for _ in tl.static_range(15):
        if F16:
            inv = eye - tl.dot(A.to(tl.float16), inv.to(tl.float16), out_dtype=tl.float32)
        else:
            inv = eye - tl.dot(A, inv, input_precision="ieee")
    tl.store(y_ptr + r[:, None] * BT + r[None, :], inv)


x = torch.zeros(4096, device="cuda")
y = torch.zeros(4096, device="cuda")
kb = torch.zeros(BT * 2 * DH, device="cuda", dtype=torch.bfloat16)
cases = [
    ("cumsum", k_cumsum, (x, y), dict(BT=BT)),
    ("cumsum as masked sum", k_cumsum_masked, (x, y), dict(BT=BT)),
    ("decay matrix", k_decay, (x, y), dict(BT=BT)),
    ("norm + k k^T fp32", k_norm_kk, (kb, y), dict(BT=BT, DH=DH, F16=False)),
    ("norm + k k^T fp16", k_norm_kk, (kb, y), dict(BT=BT, DH=DH, F16=True)),
    ("inverse loop fp32", k_inv_loop, (x, y), dict(BT=BT, F16=False)),
    ("inverse loop fp16", k_inv_loop, (x, y), dict(BT=BT, F16=True)),
    ("inverse unrolled fp32", k_inv_unrolled, (x, y), dict(BT=BT, F16=False)),
    ("inverse unrolled fp16", k_inv_unrolled, (x, y), dict(BT=BT, F16=True)),
]
for warps in (4, 8):
    print(f"num_warps={warps}")
    for name, kern, args, kw in cases:
        try:
            c = kern[(1,)](*args, **kw, num_warps=warps, num_stages=1)
            print(f"  {name:24s} regs {c.n_regs:3d}  spills {c.n_spills:4d}")
        except Exception as ex:
            print(f"  {name:24s} {type(ex).__name__}: {str(ex)[:120]}")
