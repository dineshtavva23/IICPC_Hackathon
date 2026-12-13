"""Where does our backbone spend its time?  (run from gdn_kernel_challenge/)

Prints the top GPU kernels (torch.profiler) for one prefill of each prefill scenario and for one eager decode step,
plus the wall time of graph-replayed decode steps.
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "my_submission"))
from gdnbench.config import load_dims  # noqa: E402
from gdnbench.weights import load_weights  # noqa: E402
from gdn_opt.backbone import Backbone  # noqa: E402

bb = Backbone(load_weights(), load_dims())
prof_kw = dict(activities=[torch.profiler.ProfilerActivity.CUDA])


def top(prof, n=14):
    rows = sorted(prof.key_averages(), key=lambda e: -e.device_time_total)[:n]
    total = sum(e.device_time_total for e in prof.key_averages()) / 1e3
    print(f"    GPU total {total:8.2f} ms")
    for e in rows:
        print(f"    {e.device_time_total / 1e3:8.2f} ms  {e.count:5d}x  {e.key[:90]}")


def ids(B, T):
    return torch.randint(1000, 150000, (B, T), device="cuda")


with torch.no_grad():
    for B, T in [(1, 4096), (8, 512)]:
        bb.prefill(ids(B, T), T)                                  # warm-up / compile
        torch.cuda.synchronize()
        with torch.profiler.profile(**prof_kw) as p:
            bb.prefill(ids(B, T), T)
            torch.cuda.synchronize()
        print(f"prefill B={B} T={T}")
        top(p)

    for B, T in [(1, 512), (32, 256)]:
        bb.prefill(ids(B, T), T + 40)
        bb.decode(ids(B, 1)[:, 0])                                # eager step + capture
        with torch.profiler.profile(**prof_kw) as p:
            bb._step()                                            # an eager step, to see the kernels
            torch.cuda.synchronize()
        print(f"decode step B={B} ctx={T} (eager)")
        top(p)
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(20):
            bb.decode(ids(B, 1)[:, 0])
        e.record()
        torch.cuda.synchronize()
        print(f"    graph-replayed step: {s.elapsed_time(e) / 20:.3f} ms")
