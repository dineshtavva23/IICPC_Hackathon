"""Time the two gdn_prefill kernels separately, per setting, with an error check (run from gdn_kernel_challenge/)."""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "my_submission"))
from gdnbench import reference  # noqa: E402
from gdn_opt import gdn_prefill as gp  # noqa: E402

H, D = 16, 128


def ms(fn, n=20):
    fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n


def err(x, ref):
    x, ref = x.double(), ref.double()
    return (x - ref).norm().item() / ref.norm().item(), (x - ref).abs().max().item() / ref.abs().max().item()


for B, T in [(1, 4096), (4, 2048), (1, 16384)]:
    torch.manual_seed(0)
    qkv = torch.randn(B, T, 3 * H * D, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    A_log, dt_bias = torch.randn(H, device="cuda"), torch.randn(H, device="cuda")
    o_ref, S_ref = reference.gdn_prefill(qkv, a, b, A_log, dt_bias)
    print(f"B={B} T={T}  (reference {ms(lambda: reference.gdn_prefill(qkv, a, b, A_log, dt_bias), 3):.2f} ms)")
    args = (qkv, a, b, A_log, dt_bias)
    for lowp, bv, sw, bvo, ow in [(0, 16, 8, 64, 4), (1, 16, 8, 64, 4), (1, 32, 8, 64, 4), (1, 16, 4, 64, 4),
                                  (1, 32, 4, 64, 4), (1, 16, 8, 32, 4), (1, 16, 8, 128, 8)]:
        aw, uw = 4, 4
        cfg = dict(lowp=bool(lowp), bv=bv, aw=aw, uw=uw, sw=sw, bvo=bvo, ow=ow)
        try:
            info = {}
            o, S = gp.run(*args, info=info, **cfg)
            eo, es = err(o, o_ref), err(S, S_ref)
            t = gp.profile_parts(*args, ms, **cfg)
            tot = ms(lambda: gp.run(*args, **cfg))
            print(f"  lowp={lowp} bv={bv:2d}/{bvo} warps={sw}/{ow}: total {tot:7.3f}  prep {t['prep']:6.3f}  "
                  f"scan {t['scan']:6.3f} ms | o {eo[0]:.1e}/{eo[1]:.1e} S {es[0]:.1e}/{es[1]:.1e}"
                  + ("" if B > 1 else f" | regs,spills {info}"))
        except Exception as ex:  # e.g. out of shared memory for one setting
            print(f"  lowp={lowp} bv={bv:2d}/{bvo} warps={sw}/{ow}: {type(ex).__name__}: {str(ex)[:100]}")
