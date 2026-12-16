"""Batched decode matmuls: F.linear (cuBLAS, the backbone's compute dtype) vs our grouped int8 tensor-core kernel
(qlinear.linear_w8g_mm), error and time at the decode step's shapes for M = 8 / 32 / 64 rows, with a small sweep of
(BN, warps, stages). Run from gdn_kernel_challenge/."""
import os
import statistics
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "my_submission"))
from gdn_opt import qlinear  # noqa: E402

SHAPES = {"w_in (gdn)": (8224, 1024), "out (gdn)": (1024, 2048), "gate_up": (7168, 1024), "down": (1024, 3584),
          "w_qkv (attn)": (5120, 1024), "o (attn)": (1024, 2048)}
COUNT = {"w_in (gdn)": 18, "out (gdn)": 18, "gate_up": 24, "down": 24, "w_qkv (attn)": 6, "o (attn)": 6}
DT = torch.bfloat16 if torch.cuda.get_device_capability() >= (8, 0) else torch.float16
CFGS = [(64, 4, 2), (128, 4, 2), (64, 4, 3), (128, 8, 3), (64, 2, 2)]


def ms(fn, n=30):
    fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n


print(f"{torch.cuda.get_device_name()}  compute dtype {DT}")
a_ = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
for _ in range(200):
    a_ @ a_
for M in (8, 32, 64):
    step16, step8 = 0.0, {c: 0.0 for c in CFGS}
    for name, (N, K) in SHAPES.items():
        torch.manual_seed(0)
        w = (torch.randn(N, K, device="cuda") * 0.02).to(DT)
        x = torch.randn(M, K, device="cuda", dtype=DT)
        ref = F.linear(x.float(), w.float())
        q, s = qlinear.quantize_g(w)
        err = ((qlinear.linear_w8g_mm(x, q, s).float() - ref).norm() / ref.norm()).item()
        t16 = statistics.median(ms(lambda: F.linear(x, w)) for _ in range(3))
        step16 += t16 * COUNT[name]
        res = []
        for c in CFGS:
            qlinear.MMG_BN, qlinear.MMG_WARPS, qlinear.MMG_STAGES = c
            t = statistics.median(ms(lambda: qlinear.linear_w8g_mm(x, q, s)) for _ in range(3))
            step8[c] += t * COUNT[name]
            res.append(f"{t * 1e3:6.1f}")
        print(f"M={M:2d} {name:13s} {DT} {t16 * 1e3:6.1f} us | int8 err {err:.1e} us " + " ".join(res))
    best = min(step8, key=step8.get)
    print(f"M={M:2d} per decode step: {str(DT)[6:]} {step16:.2f} ms; int8 " +
          "  ".join(f"{c}: {v:.2f}" for c, v in step8.items()) + f"  -> best {best}")
