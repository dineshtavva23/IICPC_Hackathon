"""Per-kernel GPU time of gdn_prefill (torch.profiler), with the bytes each kernel must move and the bandwidth that
implies (run from gdn_kernel_challenge/).     python tools/prof_prefill.py"""
import os
import sys

import torch
from torch.profiler import ProfilerActivity, profile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "my_submission"))
from gdn_opt import gdn_prefill as gp  # noqa: E402

H, D = 16, 128
a_ = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
for _ in range(200):
    a_ @ a_
for B, T in [(1, 4096), (8, 512), (1, 16384)]:
    torch.manual_seed(0)
    qkv = torch.randn(B, T, 3 * H * D, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    A_log = torch.randn(H, device="cuda") * 0.5
    dt_bias = torch.randn(H, device="cuda") * 0.5
    for _ in range(5):
        gp.gdn_prefill(qkv, a, b, A_log, dt_bias)
    torch.cuda.synchronize()
    n = 10
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            gp.gdn_prefill(qkv, a, b, A_log, dt_bias)
        torch.cuda.synchronize()
    tot = {}
    for ev in prof.key_averages():
        if ev.device_type.name == "CUDA" or "kernel" in ev.key or ev.key.startswith("_"):
            t = getattr(ev, "device_time_total", None) or getattr(ev, "cuda_time_total", 0)
            if t:
                tot[ev.key] = tot.get(ev.key, 0) + t / n / 1e3
    tokens = B * T
    s = tokens * H * D * 2                                   # one [tokens, H, D] fp16/bf16 tensor, bytes
    nchunks = B * H * ((T + 31) // 32)
    mb = {"_chunk_a_kernel": 2 * s + nchunks * 32 * 32 * (4 + 2),
          "_chunk_uw_kernel": 3 * s + 4 * s + nchunks * 32 * 32 * 4,
          "_chunk_h_kernel": 3 * s + s + nchunks * D * D * 2,
          "_chunk_o_kernel": s + nchunks * 32 * 32 * 2 + nchunks * D * D * 2 + s + s}
    print(f"B={B} T={T}")
    for k, t in sorted(tot.items(), key=lambda kv: -kv[1]):
        extra = f"  {mb[k] / 1e6:7.1f} MB  {mb[k] / t / 1e6:6.0f} GB/s" if k in mb else ""
        print(f"  {k[:40]:40s} {t:7.3f} ms{extra}")
    print(f"  total {sum(tot.values()):.3f} ms")
