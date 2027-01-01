# Gated DeltaNet kernels and a fast Qwen3.5-0.8B backbone

Submission for the IICPC Winter AI Hackathon 2026, GPU Optimisation Track, by Tavva Dinesh Reddy (IIT Hyderabad).

It contains Triton kernels for the five Gated DeltaNet operations in the challenge, and an inference backbone for
Qwen3.5-0.8B that uses them.

## Where things are

| path | contents |
|---|---|
| `gdn_kernel_challenge/my_submission/solution.py` | entry point: the five kernels and `Backbone` |
| `gdn_kernel_challenge/my_submission/gdn_opt/` | kernel and backbone source |
| `gdn_kernel_challenge/my_submission/docs/` | technical documents: one page per kernel, and one for the backbone |
| `gdn_kernel_challenge/tools/` | benchmarks, stress tests and profilers used in development |
| `benchmarks/baseline_t4.md` | measurement log, including the experiments that were dropped |
| `gdn_kernel_challenge/gdnbench/`, `evaluate.py` | the organizers' benchmark |

## Run it

You need Linux, an NVIDIA GPU that current Triton supports (Volta or newer), and PyTorch 2.5+ with CUDA. Triton comes
with PyTorch and compiles the kernels on first use, so there is no separate build step.

```
git clone https://github.com/dineshtavva23/IICPC_Hackathon.git
cd IICPC_Hackathon/gdn_kernel_challenge
pip install -r requirements.txt
huggingface-cli download Qwen/Qwen3.5-0.8B      # about 1.75 GB
python evaluate.py my_submission                # full run; add --quick for a short one
```

On Colab or Kaggle, `bash setup/cloud_setup.sh` from the repository root does the installation and the download.

## Results

Measured on a Tesla T4 with the organizers' benchmark code. Speedups are over the organizers' baseline, and vary
between Colab sessions.

| kernel | speedup |
|---|---|
| `conv1d_prefill` | 25.9x |
| `conv1d_decode` | 7.8x |
| `gdn_prefill` | 4.4x |
| `gdn_decode` | 4.8x |
| `gated_rmsnorm` | 7.5x |

| backbone scenario | baseline | ours | speedup |
|---|---|---|---|
| prefill, batch 1, 4096 tokens | 2499 ms | 361.2 ms | 6.9x |
| prefill, batch 8, 512 tokens | 2226 ms | 317.1 ms | 7.0x |
| decode step, batch 1, context 512 | 48.3 ms | 5.38 ms | 9.0x |
| decode step, batch 32, context 256 | 97.6 ms | 13.87 ms | 7.0x |

The backbone's top-1 agreement with the base model is 0.9994 (at least 0.98 required), with a mean KL divergence of
5.4e-4 (limit 1e-2). The kernel and backbone tables come from separate runs.

## Credits

- [PyTorch](https://pytorch.org): cuBLAS matmuls, scaled dot-product attention and CUDA graphs.
- [Triton](https://github.com/triton-lang/triton): the language and compiler for the custom kernels.
- [flash-linear-attention](https://github.com/fla-org/flash-linear-attention): ideas for the blockwise triangular
  inverse and for splitting the state pass from the output pass, re-implemented here.
- [Gated Delta Networks](https://arxiv.org/abs/2412.06464) and
  [Parallelizing Linear Transformers with the Delta Rule](https://arxiv.org/abs/2406.06484): the recurrence and its
  chunkwise form.
- Qwen3.5-0.8B (Apache 2.0) by the Qwen team, and the challenge handout by the organizers.
