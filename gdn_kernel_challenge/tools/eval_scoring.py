"""Run the handout's evaluate.py on the SCORING benchmarks (GDN_GPU_and_Scoring.pdf, section 3) instead of the
development shapes in gdnbench/settings.py, without modifying gdnbench/ or evaluate.py: the settings objects are
replaced in place before evaluate.py runs. Run from gdn_kernel_challenge/:

    python tools/eval_scoring.py [--bf16] [--points] EVALUATE_ARGS...
    e.g.  python tools/eval_scoring.py my_submission --quick
          python tools/eval_scoring.py --bf16 my_submission --e2e-only --quick     # bf16 backbone path on a T4

--bf16    forces our backbone's compute dtype to bf16 (the default is fp16 on every GPU), to compare the two.
--skip=A,B  leaves out the named end-to-end scenarios. On a 15 GB T4 the baseline itself runs out of memory in
          prefill_b8_t4096 (its attention asks for one 4 GiB block; ours peaks at +2.1 GiB), so use
          --skip=prefill_b8_t4096 there; the 24 GB L4 runs every scenario.
--points  prints each benchmark's points weight next to the report (scoring is points x best_time / your_time).
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)

args = sys.argv[1:]
bf16 = "--bf16" in args
show_points = "--points" in args
skip = {n for a in args if a.startswith("--skip=") for n in a[len("--skip="):].split(",")}
args = [a for a in args if a not in ("--bf16", "--points") and not a.startswith("--skip=")]

from gdnbench import settings  # noqa: E402

# Section 3.1 (kernels) and 3.2 (end-to-end) of GDN_GPU_and_Scoring.pdf, with their points.
SCORING_SHAPES = {
    "gdn_prefill": [((64, 512), 10), ((1, 16384), 5)],
    "gdn_decode": [(512, 10), (64, 5)],
    "gated_rmsnorm": [(1048576, 2), (1024, 2)],
    "conv1d_prefill": [((64, 512), 2), ((1, 16384), 1)],
    "conv1d_decode": [(512, 2), (64, 1)],
}
SCORING_SCENARIOS = [
    (dict(name="prefill_b1_t4096", kind="prefill", batch=1, prompt=4096), 5),
    (dict(name="prefill_b8_t512", kind="prefill", batch=8, prompt=512), 5),
    (dict(name="prefill_b8_t4096", kind="prefill", batch=8, prompt=4096), 10),
    (dict(name="decode_b1_ctx4096", kind="decode", batch=1, prompt=4096, steps=32), 10),
    (dict(name="decode_b64_ctx1024", kind="decode", batch=64, prompt=1024, steps=32), 10),
]
for k, v in SCORING_SHAPES.items():
    settings.BENCH_SHAPES[k][:] = [s for s, _ in v]
settings.E2E_SCENARIOS[:] = [d for d, _ in SCORING_SCENARIOS if d["name"] not in skip]

if bf16:
    import torch
    sub = next((a for a in args if not a.startswith("-")), None)
    if sub is None:
        sys.exit("--bf16 needs the submission directory")
    sys.path.insert(0, os.path.abspath(os.path.join(ROOT, sub)))
    from gdn_opt import backbone  # noqa: E402  (the module evaluate.py's solution.py will import)
    backbone.COMPUTE_DTYPE = torch.bfloat16
    print("backbone compute dtype forced to bf16")

if show_points:
    for k, v in SCORING_SHAPES.items():
        print(f"points  {k:15s} " + "  ".join(f"{s}: {p}" for s, p in v))
    for d, p in SCORING_SCENARIOS:
        print(f"points  {d['name']:20s} {p}")

sys.argv = [os.path.join(ROOT, "evaluate.py")] + args
os.chdir(ROOT)
runpy.run_path(os.path.join(ROOT, "evaluate.py"), run_name="__main__")
