"""Decode kernels: conv1d_decode old (git revision) vs current, and a gdn_decode tile sweep (run from
gdn_kernel_challenge/).   python tools/bench_decode.py OLD_REV

Times are medians of alternating rounds after a GPU warm-up; also prints achieved memory bandwidth.
"""
import importlib.util
import os
import statistics
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "my_submission"))
from gdn_opt import conv, gdn_decode as gd  # noqa: E402


def load_old(rev):
    src = subprocess.run(["git", "show", f"{rev}:gdn_kernel_challenge/my_submission/gdn_opt/conv.py"], cwd=ROOT,
                         check=True, capture_output=True, text=True).stdout
    path = os.path.join(tempfile.mkdtemp(), "conv_old.py")
    open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location("conv_old", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ms(fn, n=50):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n


def med(fns, rounds=7):
    ts = [[] for _ in fns]
    for _ in range(rounds):
        for i, f in enumerate(fns):
            ts[i].append(ms(f))
    return [statistics.median(t) for t in ts]


old = load_old(sys.argv[1])
x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
for _ in range(200):
    x @ x
torch.cuda.synchronize()

H, D, K = 16, 128, 4
C = 3 * H * D
print("conv1d_decode")
for B in (1, 32, 256):
    xs = torch.randn(B, C, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(C, K, device="cuda", dtype=torch.bfloat16)
    st0 = torch.randn(B, C, K, device="cuda", dtype=torch.bfloat16)
    s1, s2 = st0.clone(), st0.clone()
    y1, y2 = old.conv1d_decode(xs, s1, w), conv.conv1d_decode(xs, s2, w)
    ok = torch.equal(s1, s2) and (y1.float() - y2.float()).abs().max().item() < 1e-2
    cfgs = [(256, 2), (128, 1), (256, 1), (512, 4), (1024, 4), (512, 2)]
    sa, sb = st0.clone(), st0.clone()
    fns = [lambda: old.conv1d_decode(xs, sa, w)] + [lambda bc=bc, wp=wp: conv.conv1d_decode(xs, sb, w, bc, wp)
                                                   for bc, wp in cfgs]
    ts = med(fns)
    gb = (2 * B * C * K * 2 + 2 * B * C * 2) / 1e9
    print(f"  B={B:3d} same={ok}  old {ts[0] * 1e3:7.1f} us ({gb / ts[0] * 1e3:5.0f} GB/s)  " +
          "  ".join(f"bc={bc} w={wp}: {t * 1e3:6.1f}" for (bc, wp), t in zip(cfgs, ts[1:])))

print("gdn_decode")
for B in (1, 32, 256):
    qkv = torch.randn(B, C, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(B, H, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(B, H, device="cuda", dtype=torch.bfloat16)
    A_log, dt = torch.randn(H, device="cuda"), torch.randn(H, device="cuda")
    S = torch.randn(B, H, D, D, device="cuda") * 0.01
    cfgs = [(None, None), (16, 4), (32, 4), (32, 8), (64, 8), (16, 2), (32, 2), (64, 4)]
    fns = [lambda bv=bv, wp=wp: gd.gdn_decode(qkv, a, b, A_log, dt, S, bv, wp) for bv, wp in cfgs]
    ts = med(fns)
    gb = 2 * S.numel() * 4 / 1e9
    print(f"  B={B:3d}  " + "  ".join(f"{'default' if bv is None else f'bv={bv} w={wp}'}: {t * 1e3:6.1f} us "
                                     f"({gb / t * 1e3:3.0f} GB/s)" for (bv, wp), t in zip(cfgs, ts)))
