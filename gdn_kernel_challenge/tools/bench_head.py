"""Batch-1 decode output head (248,320 x 1024): cuBLAS F.linear vs our GEMV over a transposed fp16 copy and over
int8, with a (BN, BK, warps, stages) sweep. Run from gdn_kernel_challenge/."""
import os
import statistics
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "my_submission"))
from gdn_opt.qlinear import linear_w8, quantize  # noqa: E402

CFGS = [(128, 128, 4, 1), (128, 64, 4, 1), (256, 64, 4, 1), (256, 128, 8, 1), (64, 128, 4, 1), (128, 256, 4, 1),
        (256, 32, 4, 1), (128, 128, 8, 1), (128, 128, 4, 2), (512, 32, 8, 1)]


def ms(fn, n=20):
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
N, K = 248320, 1024
w = (torch.randn(N, K, device="cuda") * 0.02).half()
x = torch.randn(1, K, device="cuda", dtype=torch.float16)
ref = F.linear(x, w).float()
wt = w.t().contiguous()
q, s = quantize(w)
print(f"cuBLAS fp16: {statistics.median(ms(lambda: F.linear(x, w)) for _ in range(5)) * 1e3:7.1f} us")
for name, args in (("fp16 GEMV", (wt, None)), ("int8 GEMV", (q, s))):
    err = ((linear_w8(x, *args).float() - ref).norm() / ref.norm()).item()
    res = []
    for cfg in CFGS:
        t = statistics.median(ms(lambda: linear_w8(x, *args, cfg)) for _ in range(5))
        res.append(f"{'/'.join(map(str, cfg))} {t * 1e3:6.1f}")
    print(f"{name} (rel err {err:.1e}): " + "  ".join(res))
