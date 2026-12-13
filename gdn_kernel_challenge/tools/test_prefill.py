"""Check the two gdn_prefill kernels separately against PyTorch, intermediate by intermediate.

    python tools/test_prefill.py          (run from gdn_kernel_challenge/)

1. _chunk_prep_kernel: u, w, qd, kd, attn, cd vs. the same quantities computed in fp64 PyTorch.
2. _chunk_scan_kernel fed with the PyTorch intermediates: o and the final state vs. reference.gdn_prefill.
3. The full gdn_prefill vs. reference.gdn_prefill.
"""
import os
import sys

import torch
import torch.nn.functional as F
import triton

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "my_submission"))
from gdnbench import reference  # noqa: E402
from gdn_opt import gdn_prefill as gp  # noqa: E402

H, D, BT = 16, 128, gp.BT
dev = "cuda"


def torch_intermediates(qkv, a, b, A_log, dt_bias):
    B, T, _ = qkv.shape                                          # computed on the CPU in float64
    q, k, v, g, beta = reference.prepare(qkv.cpu(), a.cpu(), b.cpu(), A_log.cpu(), dt_bias.cpu())
    q, k, v, g, beta = (x.double() for x in (q, k, v, g, beta))
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))            # [B,H,T,D]
    g, beta = g.transpose(1, 2), beta.transpose(1, 2)            # [B,H,T]
    NT = triton.cdiv(T, BT)
    pad = NT * BT - T
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    g, beta = F.pad(g, (0, pad)), F.pad(beta, (0, pad))
    q, k, v = (x.reshape(B * H, NT, BT, D) for x in (q, k, v))
    g, beta = g.reshape(B * H, NT, BT), beta.reshape(B * H, NT, BT)
    gc = g.cumsum(-1)
    lower = torch.ones(BT, BT, dtype=torch.bool).tril()
    decay = (gc[..., :, None] - gc[..., None, :]).masked_fill(~lower, float("-inf")).exp()
    A = ((k * beta[..., None]) @ k.transpose(-1, -2) * decay).tril(-1)
    inv = torch.linalg.inv(torch.eye(BT, dtype=A.dtype) + A)
    u = inv @ (v * beta[..., None])
    w = inv @ (k * (beta * gc.exp())[..., None])
    qd = q * gc.exp()[..., None]
    kd = k * (gc[..., -1:] - gc).exp()[..., None]
    attn = (q @ k.transpose(-1, -2)) * decay
    cd = gc[..., -1].exp()
    out = dict(u=u, w=w, qd=qd, kd=kd, attn=attn, cd=cd)
    return {n: t.to(dev) for n, t in out.items()}, NT


def err(x, ref):
    x, ref = x.double(), ref.double()
    return f"rel_l2={((x - ref).norm() / ref.norm().clamp_min(1e-30)).item():.2e}  " \
           f"max_rel={((x - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item():.2e}"


for B, T in [(1, 1), (1, 32), (2, 37), (1, 200)]:
    torch.manual_seed(0)
    qkv = torch.randn(B, T, 3 * H * D, device=dev, dtype=torch.bfloat16)
    a = torch.randn(B, T, H, device=dev, dtype=torch.bfloat16)
    b = torch.randn(B, T, H, device=dev, dtype=torch.bfloat16)
    A_log = torch.randn(H, device=dev) * 0.5
    dt_bias = torch.randn(H, device=dev) * 0.5
    ref, NT = torch_intermediates(qkv, a, b, A_log, dt_bias)
    print(f"--- B={B} T={T} (NT={NT})")

    f32 = dict(dtype=torch.float32, device=dev)
    u = torch.empty(B * H, NT * BT, D, **f32)
    w, qd, kd = torch.empty_like(u), torch.empty_like(u), torch.empty_like(u)
    attn = torch.empty(B * H, NT, BT, BT, **f32)
    cd = torch.empty(B * H, NT, **f32)
    gp._chunk_prep_kernel[(NT, B * H)](qkv, a, b, A_log, dt_bias, u, w, qd, kd, attn, cd, T, NT, D ** -0.5,
                                        H=H, D=D, BT=BT, LOWP=False, num_warps=4, num_stages=1)
    torch.cuda.synchronize()
    got = dict(u=u.view(B * H, NT, BT, D), w=w.view(B * H, NT, BT, D), qd=qd.view(B * H, NT, BT, D),
               kd=kd.view(B * H, NT, BT, D), attn=attn, cd=cd)
    for name in ref:
        print(f"  prep {name:5s} {err(got[name], ref[name])}")

    # scan fed with exact intermediates
    o = torch.empty(B, T, H, D, dtype=torch.bfloat16, device=dev)
    S = torch.empty(B, H, D, D, **f32)
    r32 = {n: t.float().contiguous() for n, t in ref.items()}
    gp._chunk_scan_kernel[(D // 32, B * H)](r32["u"], r32["w"], r32["qd"], r32["kd"], r32["attn"], r32["cd"], o, S,
                                           T, NT, H=H, D=D, BT=BT, BV=32, LOWP=False, num_warps=4,
                                           num_stages=1)
    o_ref, S_ref = reference.gdn_prefill(qkv, a, b, A_log, dt_bias)
    print(f"  scan o     {err(o, o_ref)}")
    print(f"  scan S     {err(S, S_ref)}")
    o2, S2 = gp.gdn_prefill(qkv, a, b, A_log, dt_bias)
    print(f"  full o     {err(o2, o_ref)}")
    print(f"  full S     {err(S2, S_ref)}")
