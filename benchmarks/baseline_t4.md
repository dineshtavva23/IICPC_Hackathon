# Baseline timings: Colab T4

`python evaluate.py --baseline --quick` on 2026-12-12. The setup was a Tesla T4 (sm_75, 15 GB), torch 2.14.1+cu130, Triton 3.8.0 and nvcc 13.0. The run took 163 s. Every check passed and every speedup was 1.00x, as expected for the baseline against itself.

A T4 has no bf16 tensor cores, so these numbers are only a local reference. The scoring GPU has not been announced.

## End to end (organizers' pipeline, reference kernels)

| scenario | time |
|---|---|
| prefill_b1_t4096 | 2447 ms |
| prefill_b8_t512 | 2203 ms |
| decode_b1_ctx512 (per step) | 45.1 ms |
| decode_b32_ctx256 (per step) | 96.7 ms |

Top-1 agreement on the dev set was 100% over 1712 positions.

## Kernels (median GPU time)

| kernel | shape | time |
|---|---|---|
| conv1d_prefill | 1×4096 / 4×2048 / 1×16384 | 11.8 / 23.5 / 47.0 ms |
| conv1d_decode | B = 1 / 32 / 256 | 0.027 / 0.123 / 1.114 ms |
| gdn_prefill | 1×4096 / 4×2048 / 1×16384 | 22.8 / 38.4 / 102.2 ms |
| gdn_decode | B = 1 / 32 / 256 | 0.089 / 1.489 / 11.31 ms |
| gated_rmsnorm | N = 16 / 4096 / 65536 / 262144 | 0.031 / 0.109 / 2.374 / 9.308 ms |

## First observations

- **Most prefill time is outside the five GDN kernels.** At prefill_b1_t4096, the 18 layers' gdn_prefill, conv1d_prefill and gated_rmsnorm add up to only about 0.67 s of the 2.45 s. The rest is projections, MLPs, attention, norms and the LM head, which is backbone (part 2) territory. `profile_slots.py` will show the exact split.
- **conv1d_prefill is very slow for what it does.** It takes 11.8 ms for a 4-tap filter over 50 MB of activations, so a simple fused kernel should be far faster.
- **Decode at B = 1 (45 ms per step) is launch-bound.** CUDA graphs are the obvious first step.
