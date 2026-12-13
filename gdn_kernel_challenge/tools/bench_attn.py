"""Triton causal attention vs the SDPA path the backbone used before (run from gdn_kernel_challenge/).

Uses the model's real attention shapes; prints max/mean error vs fp32 SDPA, time and regs/spills per config.
"""
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "my_submission"))
from gdnbench.config import load_dims  # noqa: E402
from gdn_opt.attention import causal_attention  # noqa: E402

d = load_dims()
H, KVH, D = d.n_heads, d.n_kv_heads, d.head_dim
rep = H // KVH
scale = D ** -0.5
dt = torch.float16 if torch.cuda.get_device_capability() < (8, 0) else torch.bfloat16
print(f"H={H} KVH={KVH} D={D} dtype={dt}")


def timeit(fn, n=10):
    fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n


def sdpa(q, k, v):
    o = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1),
                                       is_causal=True, scale=scale)
    return o.transpose(1, 2).contiguous()


for B, T in [(1, 4096), (8, 512), (2, 1000), (3, 1)]:
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(B, T, H, D, device="cuda", generator=g).to(dt).transpose(1, 2)   # strided like the backbone
    k = torch.randn(B, T, KVH, D, device="cuda", generator=g).to(dt).transpose(1, 2)
    v = torch.randn(B, T, KVH, D, device="cuda", generator=g).to(dt).transpose(1, 2)
    ref = sdpa(q.float(), k.float(), v.float())
    print(f"B={B} T={T}: sdpa {timeit(lambda: sdpa(q, k, v)):7.3f} ms  "
          f"err {(sdpa(q, k, v).float() - ref).abs().max().item():.2e}")
    for bm, bn, bd, dv, w, st in [(64, 32, 64, 128, 4, 1), (64, 32, 64, 256, 8, 1), (32, 32, 64, 256, 4, 1),
                                  (64, 64, 64, 128, 4, 1), (64, 32, 32, 128, 4, 1), (128, 32, 64, 128, 8, 1),
                                  (64, 32, 64, 128, 4, 2), (64, 64, 32, 128, 8, 1)]:
        info = {}
        cfg = f"bm={bm:3d} bn={bn:2d} bd={bd:2d} dv={dv:3d} w={w} st={st}"
        try:
            o = causal_attention(q, k, v, scale, bm, bn, bd, dv, w, st, info)
            err = (o.float() - ref).abs()
            t = timeit(lambda: causal_attention(q, k, v, scale, bm, bn, bd, dv, w, st))
            print(f"  {cfg}: {t:7.3f} ms  err max {err.max().item():.2e} "
                  f"mean {err.mean().item():.2e}  regs {info['regs']} spills {info['spills']}")
        except Exception as ex:  # noqa: BLE001
            print(f"  {cfg}: {type(ex).__name__}: {str(ex)[:100]}")
