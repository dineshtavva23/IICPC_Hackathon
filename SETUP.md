# Setup

Neither of our laptops has an NVIDIA GPU, so code is written locally and **run on Colab or Kaggle**.

```
IICPC_Hackathon/
├── gdn_kernel_challenge/        the organizers' handout (don't edit gdnbench/ or evaluate.py)
│   └── my_submission/           OUR work: solution.py, kernel sources, docs/
├── notebooks/gdn_dev.ipynb      open this on Colab or Kaggle
└── setup/cloud_setup.sh         installs what's missing, downloads the model, checks the GPU
```

## Which GPU to use

| platform | GPU | compute capability | use it for |
|---|---|---|---|
| Colab (free) | T4, 16 GB | sm_75 | correctness, rough timing |
| Colab (Pro) | L4 / A100 | sm_89 / sm_80 | **best**: bf16 tensor cores, closest to a likely scoring GPU |
| Kaggle | GPU T4 x2 | sm_75 | correctness, rough timing (only one GPU is used) |
| Kaggle | P100 | sm_60 | **avoid**: current Triton does not support it, and there is no bf16 |

The scoring GPU hasn't been announced yet. A T4 has no bf16 tensor cores, so speedups measured on it can differ a lot from the final ones. Correctness results are valid on any of these GPUs. A 16 GB T4 is enough for the full `evaluate.py` without `--share-weights`.

## One-time: a GitHub token, so the cloud can clone our private repo

Each of us creates a **classic** token at GitHub > Settings > Developer settings > Personal access tokens > Tokens (classic), with the `repo` scope.

Store the token as a secret named `GITHUB_TOKEN`, never in the notebook:
- **Colab:** the key icon in the left sidebar > add `GITHUB_TOKEN` > turn on notebook access.
- **Kaggle:** Add-ons > Secrets > add `GITHUB_TOKEN`, attached to the notebook. Also turn on **Internet** in the notebook settings (this needs a phone-verified account).

## Each session

1. Open `notebooks/gdn_dev.ipynb`:
   - **Colab:** File > Open notebook > GitHub tab, and tick "Include private repos". Or upload the file.
   - **Kaggle:** File > Import Notebook. Then set the accelerator to GPU T4 x2.
2. Run the cells top to bottom. They clone or update the repo, run `setup/cloud_setup.sh`, then the evaluator.
3. The first run downloads the model (about 1.75 GB). Later runs in the same session reuse it.

## Workflow

- Edit and commit on a laptop, push to `Kernel_Optimisation`, then re-run the notebook's "update" cell to pull.
- Always `git pull --rebase` before pushing, since we both push to `main`.
- Useful commands (run from `gdn_kernel_challenge/`):
  ```
  python evaluate.py --baseline --quick                                  # sanity check: every speedup ~1.0
  python evaluate.py my_submission --slots gdn_decode --kernels-only --quick
  python evaluate.py my_submission --e2e-only --quick
  python profile_slots.py my_submission                                  # where the time goes
  python evaluate.py my_submission                                       # full run -> my_submission/score.json
  ```
