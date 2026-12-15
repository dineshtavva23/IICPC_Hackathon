"""Batch-1 decode matmuls: fp16 F.linear (cuBLAS) vs our grouped int8 split-K GEMV (qlinear.linear_w8g), error and
time at the decode step's shapes, with a sweep of the target program count and tile width. Run from
gdn_kernel_challenge/."""
import os
import statistics
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "my_submission"))
from gdn_opt import qlinear  # noqa: E402

SHAPES = {"w_in (gdn)": (8224, 1024), "out (gdn)": (1024, 2048), "gate_up": (7168, 1024), "down": (1024, 3584),
          "w_qkv (attn)": (5120, 1024), "o (attn)": (1024, 2048)}


def ms(fn, n=50):
    fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n


a_ = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
for _ in range(200):
    a_ @ a_
tot16, tot8 = 0.0, {}
for name, (N, K) in SHAPES.items():
    torch.manual_seed(0)
    w = (torch.randn(N, K, device="cuda") * 0.02).half()
    x = torch.randn(1, K, device="cuda", dtype=torch.float16)
    ref = F.linear(x.float(), w.float())
    q, s = qlinear.quantize_g(w)
    err = ((qlinear.linear_w8g(x, q, s).float() - ref).norm() / ref.norm()).item()
    t16 = statistics.median(ms(lambda: F.linear(x, w)) for _ in range(5))
    tot16 += t16
    res = []
    for tp in (80, 160, 320):
        for bn in (64, 128, 256):
            qlinear.TARGET_PROGRAMS, qlinear.BN8 = tp, bn
            t = statistics.median(ms(lambda: qlinear.linear_w8g(x, q, s)) for _ in range(5))
            tot8[(tp, bn)] = tot8.get((tp, bn), 0.0) + t
            res.append(f"{tp}/{bn} {t * 1e3:5.1f}")
    print(f"{name:13s} N={N:5d} K={K}: fp16 {t16 * 1e3:5.1f} us | int8g err {err:.1e} | us: " + "  ".join(res))
print(f"sum fp16 {tot16 * 1e3:.1f} us; int8g " + "  ".join(f"{k[0]}/{k[1]} {v * 1e3:.1f}" for k, v in tot8.items()))
