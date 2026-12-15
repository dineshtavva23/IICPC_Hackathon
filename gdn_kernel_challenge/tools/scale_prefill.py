"""Where is gdn_prefill limited? Per kernel: registers / spills, and GPU time (torch.profiler) as the batch doubles at
a fixed length. Time that stays flat while B doubles means the kernel is latency bound (idle SMs); time that doubles
means it is throughput bound. Run from gdn_kernel_challenge/:
    python tools/scale_prefill.py [NAME=VALUE ...]      (overrides int constants of gdn_prefill, e.g. O_WARPS=8)"""
import os
import time
import sys

import torch
from torch.profiler import ProfilerActivity, profile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "my_submission"))
from gdn_opt import gdn_prefill as gp  # noqa: E402

for kv in sys.argv[1:]:
    k, v = kv.split("=")
    setattr(gp, k, int(v))
    print(f"override {k}={v}")

H, D = 16, 128
a_ = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
for _ in range(300):
    a_ @ a_


def inputs(B, T):
    torch.manual_seed(0)
    qkv = torch.randn(B, T, 3 * H * D, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    return qkv, a, b, torch.randn(H, device="cuda") * 0.5, torch.randn(H, device="cuda") * 0.5


info = {}
args = inputs(1, 4096)
gp.run(*args, lowp=gp.LOWP, bv=gp.BV, aw=gp.A_WARPS, uw=gp.UW_WARPS, sw=gp.SCAN_WARPS, info=info, bvo=gp.BVO,
       ow=gp.O_WARPS)
print("regs/spills: " + "  ".join(f"{k} {r}/{s}" for k, (r, s) in info.items()))

rows = {}
for B in (1, 2, 4, 8, 1):                      # B=1 again last: a check that clocks were stable
    args = inputs(B, 4096)
    t0 = time.time()
    while time.time() - t0 < 2.0:              # T4 clocks ramp and throttle: warm up by time, not count
        gp.gdn_prefill(*args)
        torch.cuda.synchronize()
    n = 5
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            gp.gdn_prefill(*args)
        torch.cuda.synchronize()
    for ev in prof.key_averages():
        if ev.key.startswith("_chunk"):
            t = getattr(ev, "device_time_total", None) or getattr(ev, "cuda_time_total", 0)
            rows.setdefault(ev.key, {})[B] = min(rows.get(ev.key, {}).get(B, 1e9), t / n / 1e3)
    del args
    torch.cuda.empty_cache()
print(f"{'kernel (B x 4096)':22s}" + "".join(f"{'B=' + str(B):>10s}" for B in (1, 2, 4, 8)) + "   us per chunk-step (B=1)")
for k, r in rows.items():
    print(f"{k[:22]:22s}" + "".join(f"{r.get(B, 0):9.3f} " for B in (1, 2, 4, 8))
          + (f"   {r[1] * 1e3 / 128:.1f}" if "_h_" in k else ""))
print("total " + "  ".join(f"B={B}: {sum(r.get(B, 0) for r in rows.values()):.3f} ms" for B in (1, 2, 4, 8)))
