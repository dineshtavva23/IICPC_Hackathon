"""Int8 weight-only linear vs fp16 F.linear at the decode step's shapes: error, time and bandwidth, and a (BN, warps)
sweep of (BN, BK, warps, stages). Run from gdn_kernel_challenge/."""
import os
import statistics
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "my_submission"))
from gdn_opt.qlinear import linear_w8, quantize  # noqa: E402

SHAPES = {"w_in (gdn)": (8224, 1024), "out (gdn)": (1024, 2048), "gate_up": (7168, 1024), "down": (1024, 3584),
          "w_qkv (attn)": (5120, 1024), "o (attn)": (1024, 2048), "lm head": (248320, 1024)}
GEMV = [(64, 64, 4, 1), (128, 64, 4, 1), (256, 64, 4, 1), (128, 128, 4, 1), (256, 32, 4, 1), (128, 64, 8, 1),
        (64, 128, 2, 1), (128, 64, 4, 2)]
MM = [(64, 64, 4, 2), (32, 64, 4, 2), (128, 64, 4, 2), (64, 128, 4, 2), (64, 64, 4, 1), (64, 64, 8, 2),
      (32, 128, 4, 3), (128, 32, 4, 3)]


def ms(fn, n=30):
    fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n


a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
for _ in range(100):
    a @ a
torch.cuda.synchronize()
for name, (N, K) in SHAPES.items():
    w = (torch.randn(N, K, device="cuda") * 0.02).half()
    q, s = quantize(w)
    for M in (1, 32):
        x = torch.randn(M, K, device="cuda", dtype=torch.float16)
        ref = F.linear(x, w).float()
        err = ((linear_w8(x, q, s).float() - ref).norm() / ref.norm()).item()
        t16 = statistics.median(ms(lambda: F.linear(x, w)) for _ in range(5))
        res = []
        for cfg in (GEMV if M == 1 else MM):
            try:
                t = statistics.median(ms(lambda: linear_w8(x, q, s, cfg)) for _ in range(5))
                res.append(f"{'/'.join(map(str, cfg))} {t * 1e3:6.1f}")
            except Exception as ex:  # noqa: BLE001
                res.append(f"{'/'.join(map(str, cfg))} {type(ex).__name__}")
        print(f"{name:13s} M={M:2d} N={N:6d} K={K}: fp16 {t16 * 1e3:6.1f} us ({N * K * 2 / t16 / 1e6:4.0f} GB/s) "
              f"| w8 rel err {err:.1e} | us: " + "  ".join(res))
