"""Time the two gdn_prefill kernels separately (run from gdn_kernel_challenge/)."""
import os
import sys

import torch
import triton

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "my_submission"))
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


for B, T in [(1, 4096), (4, 2048), (1, 16384)]:
    qkv = torch.randn(B, T, 3 * H * D, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    A_log, dt_bias = torch.randn(H, device="cuda"), torch.randn(H, device="cuda")
    print(f"B={B} T={T}: total {ms(lambda: gp.gdn_prefill(qkv, a, b, A_log, dt_bias)):.3f} ms")
    for name, t in gp.profile_parts(qkv, a, b, A_log, dt_bias, ms).items():
        print(f"    {name:6s} {t:.3f} ms")
