"""gated_rmsnorm tile sweep: rows per program x warps, at the benchmark's row counts (run from gdn_kernel_challenge/).

Medians of alternating rounds after a GPU warm-up; prints achieved bandwidth (x, z read + y written, bf16).
"""
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "my_submission"))
from gdn_opt.rmsnorm import gated_rmsnorm  # noqa: E402


def ms(fn, n=50):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n


x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
for _ in range(200):
    x @ x
torch.cuda.synchronize()
D = 128
cfgs = [(16, 4), (8, 2), (16, 2), (32, 4), (64, 4), (64, 8), (128, 8), (32, 8), (4, 1)]
for N in (16, 4096, 65536, 262144):
    xs = torch.randn(N, D, device="cuda", dtype=torch.bfloat16)
    zs = torch.randn(N, D, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(D, device="cuda")
    ref = gated_rmsnorm(xs, zs, w, 1e-6)
    ts = [[] for _ in cfgs]
    for _ in range(7):
        for i, (bn, wp) in enumerate(cfgs):
            ts[i].append(ms(lambda: gated_rmsnorm(xs, zs, w, 1e-6, bn, wp)))
    for bn, wp in cfgs:
        assert torch.equal(gated_rmsnorm(xs, zs, w, 1e-6, bn, wp), ref)
    gb = 3 * N * D * 2 / 1e9
    print(f"N={N:6d}: " + "  ".join(f"bn={bn} w={wp}: {statistics.median(t) * 1e3:6.1f} us "
                                     f"({gb / statistics.median(t) * 1e3:3.0f} GB/s)" for (bn, wp), t in zip(cfgs, ts)))
