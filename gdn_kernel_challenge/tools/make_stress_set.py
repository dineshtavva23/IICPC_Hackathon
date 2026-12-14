"""Build a larger end-to-end test set that reaches the limits the hidden set may use (problem statement 4.1): batch
sizes up to 64, prompts up to 4096 tokens, up to 256 decode steps, plus odd sizes. Same format as
data/dev_test_set.json, built with the handout's own gdnbench.e2e_bench.make_test_set.

    python tools/make_stress_set.py /tmp/stress_set.json            (run from gdn_kernel_challenge/)
    python evaluate.py my_submission --e2e-only --quick --test-set /tmp/stress_set.json
    python tools/make_stress_set.py /tmp/b1_set.json --b1      (batch-1 decode only: 2,560 positions)

Text: data/eval_text.txt, CODEBASE.md and Python standard-library docstrings, tokenized with the checkpoint's own
tokenizer.json (the `tokenizers` package). Without it, falls back to windows of data/eval_tokens.json stitched together.
"""
import glob
import json
import os
import pydoc
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
from gdnbench.config import model_path  # noqa: E402
from gdnbench.e2e_bench import make_test_set  # noqa: E402

CONFIGS = [  # (batch, prompt length, decode steps)
    (1, 4096, 256), (2, 4000, 64), (5, 2049, 16), (16, 1024, 32), (7, 1000, 100), (32, 511, 200),
    (64, 300, 32), (48, 129, 64), (64, 64, 128), (3, 37, 256), (1, 3, 256), (64, 1, 256),
]
B1_CONFIGS = [(1, t, 256) for t in (1, 7, 63, 200, 511, 1000, 1500, 2048, 3000, 4000)]   # --b1: batch-1 decode only


def corpus_text():
    parts = [open(os.path.join(ROOT, "data", "eval_text.txt")).read(), open(os.path.join(ROOT, "CODEBASE.md")).read()]
    for mod in ("collections", "itertools", "functools", "pathlib", "json", "re", "argparse", "logging", "typing",
                "subprocess", "threading", "asyncio", "decimal", "datetime", "random", "statistics", "unittest"):
        try:
            parts.append(pydoc.render_doc(__import__(mod), renderer=pydoc.plaintext))
        except Exception:  # noqa: BLE001
            pass
    return "\n\n".join(parts)


def token_lists():
    files = glob.glob(os.path.join(model_path(), "tokenizer.json"))
    try:
        from tokenizers import Tokenizer
        ids = Tokenizer.from_file(files[0]).encode(corpus_text()).ids
        print(f"tokenized {len(ids)} tokens with {files[0]}")
        return [ids]
    except Exception as ex:  # noqa: BLE001
        print(f"no tokenizer ({type(ex).__name__}); stitching windows of data/eval_tokens.json")
        base = json.load(open(os.path.join(ROOT, "data", "eval_tokens.json")))["token_ids"]
        out = []
        for s in range(0, 997, 97):
            out += base[s:] + base[:s]
        return [out]


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = args[0] if args else "/tmp/stress_set.json"
    cfgs = B1_CONFIGS if "--b1" in sys.argv else CONFIGS
    ts = make_test_set(token_lists(), cfgs, seed=2 if "--b1" in sys.argv else 1)
    ts["name"] = "batch-1 decode set" if "--b1" in sys.argv else \
        "stress set: batch up to 64, prompts up to 4096, up to 256 decode steps"
    ts["configs_BTD"] = [list(c) for c in cfgs]
    json.dump(ts, open(out, "w"))
    print(f"{out}: {len(cfgs)} batches, {sum(b * d for b, _, d in cfgs)} decode positions")
