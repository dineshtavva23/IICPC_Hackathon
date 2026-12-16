"""Peak GPU memory of one prefill, baseline and our Backbone measured separately, with both loaded as evaluate.py
loads them (two private weight copies on one GPU). Run from gdn_kernel_challenge/:
    python tools/mem_scenario.py [B T] [--sub-only | --base-only] [--decode=STEPS]   (decode: prefill(prompt, T+STEPS), then the steps)
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from gdnbench import baseline_slots, load_dims, load_submission  # noqa: E402
from gdnbench.backbone import SlotBackbone  # noqa: E402
from gdnbench.e2e_bench import _free  # noqa: E402
from gdnbench.weights import load_weights  # noqa: E402

nums = [int(a) for a in sys.argv[1:] if a.isdigit()]
B, T = nums if len(nums) == 2 else (8, 4096)
steps = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--decode=")), 0)
GiB = 2 ** 30

weights = load_weights()
dims = load_dims()
base = SlotBackbone(weights, dims, baseline_slots())
base_only = "--base-only" in sys.argv          # baseline alone: its own peak, without our weights on the GPU
if not base_only:
    sub = load_submission(os.path.join(HERE, "..", "my_submission"))
    mine = sub.backbone({k: v.clone() for k, v in weights.items()}, dims)
torch.cuda.synchronize()
print(f"resident after loading: {torch.cuda.memory_allocated() / GiB:.2f} GiB  (B={B}, T={T}, decode steps {steps})")

prompt = torch.randint(1000, 150000, (B, T), device="cuda")
names = ["submission"] if "--sub-only" in sys.argv else ["baseline"] if base_only else ["submission", "baseline"]
for name in names:
    bb = mine if name == "submission" else base
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    try:
        with torch.no_grad():
            bb.prefill(prompt, T + steps)
            for s_ in range(steps):
                bb.decode(prompt[:, s_])
        torch.cuda.synchronize()
        kept = torch.cuda.memory_allocated() - before
        print(f"{name:<10} peak {torch.cuda.max_memory_allocated() / GiB:6.2f} GiB  "
              f"(+{(torch.cuda.max_memory_allocated() - before) / GiB:.2f} over resident), kept after: {kept / GiB:.2f} GiB")
    except torch.cuda.OutOfMemoryError as e:
        print(f"{name:<10} OOM: {str(e)[:160]}")
    _free(bb)
