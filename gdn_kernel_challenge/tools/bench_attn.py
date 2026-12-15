"""Prefill attention: SDPA (as the backbone used it) vs gdn_opt.attn.causal_attention, time and error against an
fp32 reference, at the model's shapes (8 query heads, 2 KV heads, head_dim 256). Run from gdn_kernel_challenge/."""
import os
import statistics
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "my_submission"))
from gdn_opt.attn import causal_attention  # noqa: E402

Hq, Hk, D = 8, 2, 256
SC = D ** -0.5


def ms(fn, n=10):
    fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n


def sdpa(q, k, v):
    return F.scaled_dot_product_attention(q, k.repeat_interleave(Hq // Hk, 1), v.repeat_interleave(Hq // Hk, 1),
                                          is_causal=True, scale=SC)


a_ = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
for _ in range(200):
    a_ @ a_
for B, T in [(1, 4096), (4, 4096), (8, 512), (32, 256), (64, 64), (3, 37), (1, 1), (2, 1500)]:
    torch.manual_seed(0)
    q = torch.randn(B, Hq, T, D, device="cuda", dtype=torch.float16) * 2
    k = torch.randn(B, Hk, T, D, device="cuda", dtype=torch.float16) * 2
    v = torch.randn(B, Hk, T, D, device="cuda", dtype=torch.float16)
    ref = F.scaled_dot_product_attention(q.float(), k.float().repeat_interleave(4, 1), v.float().repeat_interleave(4, 1),
                                         is_causal=True, scale=SC)
    rel = lambda o: ((o.float() - ref).norm() / ref.norm()).item()   # noqa: E731
    res = [f"sdpa {statistics.median(ms(lambda: sdpa(q, k, v)) for _ in range(3)):7.3f} ms err {rel(sdpa(q, k, v)):.1e}"]
    for blk in (512, 1024, 2048):
        t = statistics.median(ms(lambda: causal_attention(q, k, v, SC, blk)) for _ in range(3))
        res.append(f"blk{blk} {t:7.3f} ms err {rel(causal_attention(q, k, v, SC, blk)):.1e}")
    print(f"B={B:2d} T={T:4d}: " + " | ".join(res))
