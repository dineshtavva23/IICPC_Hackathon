"""A/B-time gdn_prefill at two git revisions in one process (run from gdn_kernel_challenge/).

    python tools/ab_prefill.py OLD_REV [NEW_REV] [NAME=VALUE ...]
NEW_REV defaults to the working tree ("-" also means the working tree); NAME=VALUE overrides an int module constant
of the new version (e.g. H_STAGES=1) to isolate one change.

Colab T4 timings drift by tens of percent between runs (clock ramp-up, shared hosts), so comparing numbers from
separate runs is unreliable. This warms the GPU up, then alternates the two versions for several rounds and reports
the median of each, plus the max difference between their outputs.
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
REL = "gdn_kernel_challenge/my_submission/gdn_opt/gdn_prefill.py"
H, D = 16, 128


def load(rev, name):
    if rev is None:
        path = os.path.join(ROOT, "my_submission", "gdn_opt", "gdn_prefill.py")
    else:
        src = subprocess.run(["git", "show", f"{rev}:{REL}"], cwd=ROOT, check=True, capture_output=True,
                             text=True).stdout
        path = os.path.join(tempfile.mkdtemp(), f"{name}.py")
        open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ms(fn, n=10):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n


pos = [x for x in sys.argv[1:] if "=" not in x]
old = load(pos[0], "gp_old")
new = load(pos[1] if len(pos) > 1 and pos[1] != "-" else None, "gp_new")
for kv in (x for x in sys.argv[1:] if "=" in x):
    k, v = kv.split("=")
    setattr(new, k, int(v))
    print(f"new: {k} = {v}")
x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
for _ in range(200):                                    # ~1 s of matmuls: let the clocks settle
    x @ x
torch.cuda.synchronize()

for B, T in [(1, 4096), (4, 2048), (8, 512), (1, 16384)]:
    torch.manual_seed(0)
    qkv = torch.randn(B, T, 3 * H * D, device="cuda", dtype=torch.float16)
    a = torch.randn(B, T, H, device="cuda", dtype=torch.float16)
    b = torch.randn(B, T, H, device="cuda", dtype=torch.float16)
    A_log, dt_bias = torch.randn(H, device="cuda"), torch.randn(H, device="cuda")
    args = (qkv, a, b, A_log, dt_bias)
    o1, s1 = old.gdn_prefill(*args)
    o2, s2 = new.gdn_prefill(*args)
    diff = max((o1.float() - o2.float()).abs().max().item(), (s1 - s2).abs().max().item())
    t_old, t_new = [], []
    for _ in range(7):
        t_old.append(ms(lambda: old.gdn_prefill(*args)))
        t_new.append(ms(lambda: new.gdn_prefill(*args)))
    mo, mn = statistics.median(t_old), statistics.median(t_new)
    print(f"B={B} T={T:5d}: old {mo:7.3f} ms  new {mn:7.3f} ms  new/old {mn / mo:5.3f}  max diff {diff:.1e}")
