"""Compile each gdn_prefill Triton kernel on its own and report shared memory / registers per configuration.

    python tools/diag_prefill.py          (run from gdn_kernel_challenge/)
"""
import os
import sys

import torch
import triton

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "my_submission"))
from gdn_opt import gdn_prefill as gp  # noqa: E402

B, T, H, D, BT = 1, 128, 16, 128, gp.BT
NT = triton.cdiv(T, BT)
dev = "cuda"
qkv = torch.randn(B, T, 3 * H * D, device=dev, dtype=torch.bfloat16)
a = torch.randn(B, T, H, device=dev, dtype=torch.bfloat16)
b = torch.randn(B, T, H, device=dev, dtype=torch.bfloat16)
A_log = torch.randn(H, device=dev)
dt_bias = torch.randn(H, device=dev)
f32 = dict(dtype=torch.float32, device=dev)
u = torch.empty(B * H, NT * BT, D, **f32)
w, qd, kd = torch.empty_like(u), torch.empty_like(u), torch.empty_like(u)
attn = torch.empty(B * H, NT, BT, BT, **f32)
cd = torch.empty(B * H, NT, **f32)
o = torch.empty(B, T, H, D, dtype=torch.bfloat16, device=dev)
S = torch.empty(B, H, D, D, **f32)


def report(name, fn):
    try:
        k = fn()
        md = k.metadata
        print(f"{name:40s} OK    shared={getattr(md, 'shared', '?')}  regs={getattr(k, 'n_regs', '?')}  "
              f"spills={getattr(k, 'n_spills', '?')}")
    except Exception as e:  # noqa: BLE001
        print(f"{name:40s} FAIL  {str(e).splitlines()[0][:150]}")


for nw in (4, 8):
    for ns in (1, 2):
        report(f"prep num_warps={nw} num_stages={ns}", lambda: gp._chunk_prep_kernel.warmup(
            qkv, a, b, A_log, dt_bias, u, w, qd, kd, attn, cd, T, NT, D ** -0.5, H=H, D=D, BT=BT, NPOW=gp.NPOW,
            num_warps=nw, num_stages=ns, grid=(NT, B * H)))
for bv in (16, 32):
    for nw in (4, 8):
        report(f"scan BV={bv} num_warps={nw}", lambda: gp._chunk_scan_kernel.warmup(
            u, w, qd, kd, attn, cd, o, S, T, NT, H=H, D=D, BT=BT, BV=bv, num_warps=nw, num_stages=1,
            grid=(D // bv, B * H)))
