"""Run our Backbone alone at the extreme sizes the problem statement requires (4.1: batch 1-64, prompts 1-4096,
up to 256 decode steps): it must not raise, run out of memory or return non-finite logits. Also re-runs a batch
after a larger one (buffer reuse / re-allocation paths). Run from gdn_kernel_challenge/.
"""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from gdnbench import load_dims, load_submission  # noqa: E402
from gdnbench.weights import load_weights  # noqa: E402

CASES = [(64, 4096, 256), (1, 4096, 256), (64, 1, 256), (33, 4095, 8), (1, 1, 1), (64, 4096, 4), (2, 17, 3)]

sub = load_submission(os.path.join(HERE, "..", "my_submission"))
dims = load_dims()
bb = sub.backbone(load_weights(), dims)
ok = True
for B, T, D in CASES:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ids = torch.randint(0, dims.vocab, (B, T + D), device="cuda")
    t0 = time.time()
    try:
        lg = bb.prefill(ids[:, :T], T + D)
        fin = bool(torch.isfinite(lg.float()).all())
        assert tuple(lg.shape) == (B, dims.vocab), lg.shape
        for s in range(D):
            lg = bb.decode(ids[:, T + s])
            assert tuple(lg.shape) == (B, dims.vocab), lg.shape
            if s in (0, D - 1):
                fin &= bool(torch.isfinite(lg.float()).all())
        torch.cuda.synchronize()
        status = "ok" if fin else "NON-FINITE logits"
        ok &= fin
    except Exception as ex:  # noqa: BLE001
        status = f"FAILED {type(ex).__name__}: {str(ex)[:120]}"
        ok = False
    print(f"B={B:3d} T={T:5d} decode={D:3d}: {status}  {time.time() - t0:6.1f} s  "
          f"peak {torch.cuda.max_memory_allocated() / 2**30:5.2f} GiB")
print("ALL OK" if ok else "SOME CASES FAILED")
