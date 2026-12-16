# Baseline timings: Colab T4

`python evaluate.py --base[baseline_t4.md](baseline_t4.md)line --quick` on 2026-12-12. The setup was a Tesla T4 (sm_75, 15 GB), torch 2.14.1+cu130, Triton 3.8.0 and nvcc 13.0. The run took 163 s. Every check passed and every speedup was 1.00x, as expected for the baseline against itself.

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

## Our submission on the T4 (2026-12-13, commit 2c1577f, `evaluate.py my_submission --quick`)

Kernels (all correct):

| kernel | speedup per shape |
|---|---|
| conv1d_prefill | 27.3x / 27.5x / 27.7x |
| conv1d_decode | 4.3x / 4.6x / 7.7x |
| gdn_prefill | 3.5x / 2.7x / 3.7x |
| gdn_decode | 6.3x / 4.7x / 4.5x |
| gated_rmsnorm | 6.9x / 6.5x / 11.1x / 11.2x |

End to end (top-1 1.0000 over 1712 positions, 0 mismatches, KL 4.9e-4):

| scenario | baseline | ours | speedup |
|---|---|---|---|
| prefill_b1_t4096 | 2368 ms | 423 ms | 5.59x |
| prefill_b8_t512 | 2101 ms | 371 ms | 5.65x |
| decode_b1_ctx512 | 41.7 ms | 9.36 ms | 4.45x |
| decode_b32_ctx256 | 92.2 ms | 18.6 ms | 4.94x |
| **geometric mean** | | | **5.13x** |

Bounds to aim at: a decode step must read all weights once (about 1.5 GB in fp16, about 5 ms at the T4's ~300 GB/s),
and gdn_prefill alone is about 18 x 6.4 ms = 115 ms of the b1_t4096 prefill.

## Split scan + fused backbone elementwise (T4, 2026-12-13)

gdn_prefill as four kernels (A, uw, sequential state pass h, parallel output pass o); backbone residual add + RMSNorm
and silu(gate)*up as Triton kernels.

| kernel / scenario | baseline | ours | speedup |
|---|---|---|---|
| gdn_prefill 1x4096 | 21.97 ms | 6.73 ms | 3.26x |
| gdn_prefill 4x2048 | 35.71 ms | 14.00 ms | 2.55x |
| gdn_prefill 1x16384 | 106.14 ms | 26.14 ms | 4.06x |
| e2e prefill_b1_t4096 | 2416.44 ms | 394.56 ms | 6.13x |
| e2e prefill_b8_t512 | 2138.72 ms | 347.74 ms | 6.14x |
| e2e decode_b1_ctx512 | 51.77 ms | 8.32 ms | 6.22x |
| e2e decode_b32_ctx256 | 93.27 ms | 17.12 ms | 5.47x |

e2e correctness: top-1 1.0000 over 1712 positions, KL 4.85e-4. Output slice 32 instead of 64 measured ~0.4 ms
faster at 1x4096 in tools/bench_prefill.py.

## fp16 GDN decode state in the backbone (T4, 2026-12-13, commit 869cc90)

Full `evaluate.py my_submission --quick`. e2e correctness: top-1 1.0000 over 1712 positions (strict 0.9766),
KL 4.84e-4, PASS.

| scenario | baseline | ours | speedup |
|---|---|---|---|
| prefill_b1_t4096 | 2406.13 ms | 378.44 ms | 6.36x |
| prefill_b8_t512 | 2139.46 ms | 337.15 ms | 6.35x |
| decode_b1_ctx512 | 41.38 ms | 8.22 ms | 5.03x |
| decode_b32_ctx256 | 93.94 ms | 14.27 ms | 6.59x |

End-to-end geomean 6.05x. decode_b32 went 17.12 -> 14.27 ms. decode_b1 is unchanged in absolute time (8.32 -> 8.22
ms); its ratio moved only because the baseline measured 41.4 ms here vs 51.8 ms in the previous run.

Kernels: conv1d_prefill 27.52x, conv1d_decode 5.37x, gdn_prefill 3.52x (4.34x / 2.60x / 3.85x), gdn_decode 5.11x,
gated_rmsnorm 8.66x; all correct.

## 16x16-block inverse in gdn_prefill kernel A (T4, 2026-12-13, commit 70ae1d8)

In-process A/B against 869cc90 (`tools/ab_prefill.py`, medians of 7 alternating rounds, bit-identical outputs):

| shape | old | new | new/old |
|---|---|---|---|
| 1x4096 | 6.28 ms | 5.88 ms | 0.937 |
| 4x2048 | 11.92 ms | 11.20 ms | 0.939 |
| 8x512 | 5.97 ms | 5.56 ms | 0.931 |
| 1x16384 | 24.98 ms | 23.52 ms | 0.941 |

Tried and dropped (measured, no gain or worse): Gram matrices per 16x16 block (reloads q/k, ~15% slower), fp16
tensor-core Gram matrices (no gain), state pass with num_stages=2 (no gain), a Triton flash-attention kernel for
head_dim 256 (does not fit T4 shared memory / registers: 16-80x slower than SDPA).

Full `evaluate.py my_submission --quick`: e2e PASS (top-1 1.0000, KL 4.84e-4); geomean 6.44x.

| scenario | baseline | ours | speedup |
|---|---|---|---|
| prefill_b1_t4096 | 2436.03 ms | 378.72 ms | 6.45x |
| prefill_b8_t512 | 2177.69 ms | 342.44 ms | 6.36x |
| decode_b1_ctx512 | 52.07 ms | 8.24 ms | 6.32x |
| decode_b32_ctx256 | 94.97 ms | 14.31 ms | 6.65x |

Our absolute times match the previous run within noise; the geomean moved mostly because the baseline's decode_b1
time varies between runs (41-52 ms). gdn_prefill: 5.96 / 13.32 / 24.01 ms (was 6.03 / 13.88 / 25.12 ms on the same
runtime); its ratio reads 3.46x because the baseline measured 21.9 ms at 1x4096 this time (26.1 ms before).

## Decode tiles + row-substitution inverse (T4, 2026-12-14, commit 23d29a2)

- conv1d_decode reads/writes each channel's 4-tap window as one [BC, 4] tile (was 4 strided scalar accesses);
  BC=128, 1 warp.
- gdn_decode uses 64-wide value slices with 8 warps when B*H >= 256 (~225 GB/s on the fp32 state at B=256).
- gdn_prefill kernel A inverts its 16x16 blocks by row-by-row substitution (A/B vs matmul steps: 0.966-0.971).

Full `evaluate.py my_submission --quick`: e2e PASS (top-1 1.0000, KL 4.84e-4).

| scenario | baseline | ours | speedup | ours, previous run |
|---|---|---|---|---|
| prefill_b1_t4096 | 2372.16 ms | 365.06 ms | 6.50x | 378.72 ms |
| prefill_b8_t512 | 2090.21 ms | 322.05 ms | 6.50x | 342.44 ms |
| decode_b1_ctx512 | 42.06 ms | 8.22 ms | 5.12x | 8.24 ms |
| decode_b32_ctx256 | 91.87 ms | 13.87 ms | 6.63x | 14.31 ms |

| kernel shape | ours | previous run |
|---|---|---|
| conv1d_decode 32 / 256 | 0.0205 / 0.1333 ms | 0.0272 / 0.1434 ms |
| gdn_prefill 1x4096 / 4x2048 / 1x16384 | 5.45 / 12.06 / 22.12 ms | 5.96 / 13.32 / 24.01 ms |
| gdn_decode 32 / 256 | 0.3035 / 2.380 ms | 0.3174 / 2.516 ms |

## gdn_prefill state pass (T4, 2026-12-14)

A/B medians (`tools/ab_prefill.py`, 7 alternating rounds), new/old at 1x4096 / 4x2048 / 8x512 / 1x16384:

- Prefetch the next chunk's w, kd, u and decay at the top of each step (1cc7801 vs 2ab02b3):
  0.977 / 0.989 / 0.978 / 0.981, bit-identical. Kept.
- Also compute o inside the state pass from the state in registers, dropping the h_i store/reload and the
  separate o kernel (0f4b941 vs 1cc7801): 1.317 / 1.407 / 1.366 / 1.368. Fused state pass 6.7 ms vs 2.5 + 1.4 ms
  for h + o at 1x4096. Dropped: more live tiles, and the o matmuls sit on the sequential critical path.
- BV=16 for the state pass, again: 1.11-1.16. Kept BV=32.
- gated_rmsnorm tile sweep (rows per program 4-128, 1-8 warps): 238-247 GB/s everywhere, within noise; kept 16 / 4.

## 64-token chunks (T4, 2026-12-14): dropped

Following TFLA (arXiv 2503.14376) and flash-linear-attention (chunk 64): fewer sequential state-pass steps and half
the stored states. Implemented with a 4x4-block inverse (58862f3); output within 6e-4 of BT=32.

| 1x4096, per kernel | BT=32 | BT=64 default | BT=64, 8 warps A/uw | BT=64, no prefetch, BV=BVO=16, uw slice 32 |
|---|---|---|---|---|
| A (inverse) | 1.40 ms | 1.79 ms | 1.20-4.35 ms (noisy) | 1.70-4.36 ms |
| state pass | 2.30 ms | 10.20 ms (258 spills) | 10.26 ms | 2.86 ms (0 spills) |
| o | 1.74 ms | 2.99 ms (92 spills) | 2.99 ms | 2.19 ms (0 spills) |
| whole gdn_prefill (A/B) | 1.00 | 4.01x slower | 2.94x slower | - |

On sm_75 the larger tiles do not fit in 255 registers; without spills the per-step cost still grows more than the
step count shrinks. Kept BT=32.

## Output kernel: one program per chunk (T4, 2026-12-14)

`_chunk_o` loops over NV value slices per program, loading qd and attn once. A/B vs 8be275d, new/old at
1x4096 / 4x2048 / 8x512 / 1x16384 (bit-identical output):

| setting | new/old |
|---|---|
| NV=2, 8 warps | 0.985 / 0.981 / 0.981 / 0.981 |
| NV=4, 8 warps | 0.973 / 0.973 / 0.971 / 0.975 |
| **NV=4, 4 warps (kept)** | 0.885-0.897 / 0.912-0.918 / 0.892-0.896 / 0.927-0.930 (two runs) |
| NV=4, 2 warps | 0.920 / 0.925 / 0.921 / 0.936 |
| NV=2, 4 warps | 0.907 / 0.924 / 0.902 / 0.936 |
| NV=2, BVO=64, 4 warps | 0.940 / 0.931 / 0.939 / 0.926 |
| BVO=128 (one slice), 4 warps | 3.0 (spills) |
| BVO=16 with NV=2 or 8 | 1.04-1.08 |

Full `evaluate.py my_submission --quick` at a400fa3 (this run's GPU was slower overall: baseline prefill_b1_t4096
2723.7 ms vs 2372.2 ms last time, so compare speedups): e2e PASS (top-1 1.0000, KL 4.84e-4), geomean **6.27x**.

| scenario | ours | speedup |
|---|---|---|
| prefill_b1_t4096 | 416.64 ms | 6.52x |
| prefill_b8_t512 | 346.61 ms | 6.71x |
| decode_b1_ctx512 | 8.25 ms | 5.20x |
| decode_b32_ctx256 | 14.12 ms | 6.80x |

gdn_prefill 1x4096 / 4x2048 / 1x16384: 5.41 / 11.58 / 19.57 ms (4.22x; previous run 5.45 / 12.06 / 22.12 ms).
Other kernels: conv1d_prefill 27.52x, conv1d_decode 6.40x, gdn_decode 5.31x, gated_rmsnorm 8.64x.

## Decode weights: int8 / GEMV experiments (T4, Colab, 2026-12-14)

Output head 248,320 x 1024, batch 1 (tools/bench_head.py): cuBLAS fp16 3.17 ms; our GEMV over a transposed fp16 copy
1.91–2.0 ms; our GEMV over int8 (per-row scales) 1.07–1.11 ms, rel. error 7.9e-3.

Layer weights in int8 (tools/bench_w8.py): at batch 1 no faster than cuBLAS fp16 for the small matrices (e.g. out
45 vs 21 us, down 63 vs 34 us); at batch 32 our tensor-core int8 kernel was 3–10x slower than cuBLAS. With all decode
weights int8: dev set top-1 0.9895 (18 mismatches) and decode_b32 2.4x instead of 6.8x. Dropped; layers keep fp16.

| batch-1 head | dev top-1 | b1 set (2,560 pos.) top-1 / KL | stress set top-1 | decode_b1 |
|---|---|---|---|---|
| fp16 GEMV | 1.0000 | 1.0000 / 2.70e-4 | 0.9991 | 7.91–7.97 ms |
| int8 GEMV | 1.0000 | 0.9992 / 3.37e-4 | 0.9991 | 7.04–7.14 ms |

Kept: int8 head for batch-1 decode.

## Full evaluation (no --quick) at 50e603d (T4, Colab, 2026-12-14)

`python evaluate.py my_submission`: all kernels correct (10/10, 11/11, 10/10, 11/11, 16/16); e2e top-1 1.0000 over
1712 positions, KL 5.03e-4, PASS.

| | speedup |
|---|---|
| conv1d_prefill | 27.54x |
| conv1d_decode | 6.34x |
| gdn_prefill | 3.97x (5.48 / 11.18 / 20.75 ms) |
| gdn_decode | 5.29x |
| gated_rmsnorm | 8.63x |
| prefill_b1_t4096 | 6.60x (399.9 ms) |
| prefill_b8_t512 | 6.71x (344.4 ms) |
| decode_b1_ctx512 | 6.02x (6.99 ms) |
| decode_b32_ctx256 | 6.86x (14.04 ms) |
| end-to-end geomean | 6.54x |

`python profile_slots.py my_submission` (our kernels in the reference model): slot share 10.5% / 8.6% / 30.0% / 10.3%
for the four scenarios, i.e. in the reference model the kernels are not the bottleneck; the Backbone is.

## Prefill kernels and strided inputs (T4, Colab, 2026-12-15)

Per-kernel profile of gdn_prefill at 1x16384 (tools/prof_prefill.py): state pass 46%, output 21%, kernel A 21%, uw 12%.
Kernel A ran at 42 GB/s: its 14-step substitution loop is bound by cross-warp reductions, not memory.

In-process A/B (tools/ab_prefill.py, vs ae953ab; four shapes 1x4096 / 4x2048 / 8x512 / 1x16384):

| change | new/old |
|---|---|
| kernel A with 1 warp (A_WARPS=1) | 0.930-0.940 (kept) |
| + accumulating state-pass matmuls (tl.dot acc=, w stored negated) | 0.923-0.954 (kept) |
| unrolled substitution loop / rows read from registers | 0.93-0.97 (no gain, dropped) |
| state pass with full 128-wide K (one tile, 2 dots) | 1.39-1.54 (dropped) |
| output kernel with full 128-wide K | 0.92-0.96, = default (dropped) |
| state pass BV=16 (2x programs), any warps | 1.08-1.20 (dropped; the pass is throughput-bound, B=1 x 4096 and B=8 x 512 take the same time) |
| fewer warps in uw / state pass, BK=16/64, BV=64 | 1.0-4.0 (dropped) |

Backbone prefill profile (1x4096, 355 ms GPU): attention (SDPA mem-efficient, head_dim 256) 55 ms; gdn_prefill
109 ms; cuBLAS GEMMs ~130 ms; 96 elementwise copies 17 ms, mostly .contiguous() splits of the fused GDN projection.
- Blocked cuBLAS causal attention (q-blocks, causal key skipping): 8.7 ms vs SDPA 7.8 ms at 1x4096, slower at every
  shape; dropped.
- Kernels now read the fused projection output as strided views (conv1d prefill/decode, gdn_prefill a/b, gdn_decode
  a/b, gated_rmsnorm z): the split copies are gone.

Quick evaluation at b0503a9: all kernels correct; e2e top-1 1.0000, KL 5.05e-4.

| | before (50e603d) | now |
|---|---|---|
| gdn_prefill | 3.97x | 4.59x |
| prefill_b1_t4096 | 399.9 ms, 6.60x | 360.7 ms, 6.92x |
| prefill_b8_t512 | 344.4 ms, 6.71x | 316.6 ms, 7.03x |
| decode_b1_ctx512 | 6.99 ms, 6.02x | 7.02 ms, 6.16x |
| decode_b32_ctx256 | 14.04 ms, 6.86x | 13.86 ms, 7.05x |
| end-to-end geomean | 6.54x | 6.78x |

stress_backbone.py: ALL OK, peak 7.09 GiB.

## Grouped int8 weights for the batch-1 decode step (a710c7f)

qlinear.linear_w8g: int8 weights with one fp32 scale per 64 inputs per output, split along K so narrow outputs still
fill the GPU (atomic fp32 partial sums). Used only when B == 1 (decode); prefill and batched decode stay fp16.
- Isolated, eager (tools/bench_w8.py): slower than cuBLAS fp16 per call (sum of 6 shapes 511-657 us vs 270 us): launch
  and atomics dominate outside a graph. Weight error 5.7-6.2e-3 relative.
- End to end, inside the decode CUDA graph: decode_b1_ctx512 7.02 -> 5.38 ms (6.16x -> 9.00x). Other scenarios unchanged.
- Accuracy: default set top-1 0.9994 (1 mismatch), KL 5.37e-4; batch-1 stress set top-1 0.9957, KL 6.92e-4
  (fp16 path: 0.9992). Limits 0.98 and 1e-2.

## gdn_prefill: output kernel and kernel 1 (2026-12-15)

Per-kernel probe (tools/scale_prefill.py, time-based warm-up, B x 4096): every kernel's time doubles with B, so all
four are throughput-bound even at B = 1. Registers/spills at the start: A 168/0, uw 219/0, state 246/0, o 255/36.
The state pass fits one 8-warp program per SM (246 regs x 256 threads), so B = 1's 64 programs run in two waves.

ab_prefill new/old at 1x4096 / 4x2048 / 8x512 / 1x16384:

| change | new/old | |
|---|---|---|
| output kernel: one fp32 [32 x 64] accumulator, 32-wide key steps (190 regs, 0 spills; bit-identical o) | 0.930-0.945 | kept |
| ... with 8 warps / 32-wide value slices / 64-wide key steps | 0.99-1.01 | dropped |
| old output kernel with 2 or 1 value slices per program (more spills) | 1.05 / 2.65 | dropped |
| kernel 1 reads q, k once (raw Gram matrices scaled by rk_i rk_j afterwards) | 0.979-0.983 | kept |
| kernel 1 Gram matrices on fp16 tensor cores: hi/lo split (3 products) / single product | 3.3 / 1.2 | dropped (1-warp layout conversions) |
| kernel 1 with 2 warps; BK = 16 or 64 | 1.03-1.09; ~1.0 | dropped |
| state pass without prefetch (236 regs) | 1.00 | dropped |
| state pass capped at 128 registers (2 programs per SM) | 2.0-2.7 (124-136 spills) | dropped |
| uw kernel with 32-wide slices | 1.02-1.06 | dropped |

Quick evaluation at 0d839d1: all kernels correct; gdn_prefill 4.83x (was 4.59x); e2e top-1 0.9994, KL 5.36e-4,
geomean 7.27x on a run where the baseline itself was ~7% slower than in earlier runs.
gdn_decode / conv1d_decode tile sweep (tools/bench_decode.py): current settings remain the fastest at B = 32 and 256
(225-228 GB/s); B = 1 is launch bound.

## Scoring scenarios on the T4: memory (2026-12-16)

`tools/mem_scenario.py 8 4096` (both backbones loaded, as in evaluate.py; 3.55 GiB resident):
our prefill peaks at +2.07 GiB and keeps 0.46 GiB of caches; the baseline OOMs asking for a single 4 GiB block
(SDPA on sm_75). So `prefill_b8_t4096` cannot be timed on a 15 GB T4 (use `eval_scoring.py --skip=prefill_b8_t4096`);
the 24 GB L4 fits it. Backbone dtype: fp16 top-1 0.9994 vs bf16 0.9901 (17 mismatches / 1712) -> fp16 everywhere.

Baseline alone (`mem_scenario.py ... --base-only`, 1.42 GiB resident): peak +11.70 GiB at B=64 ctx 1024 (+32 decode
steps), +11.41 GiB at B=8 T=4096. Ours at B=64 ctx 1024 + 32 steps: peak +3.05 GiB, keeps 1.44 GiB (caches, graph).
So on the T4 both decode_b64_ctx1024 and prefill_b8_t4096 OOM inside the baseline. On the L4 (24 GB):
3.55 resident + 1.44 ours kept + 11.7 baseline peak ~ 16.7 GiB, about 5 GiB of headroom.

Scoring run on the T4 (`eval_scoring.py my_submission --quick --skip=prefill_b8_t4096`, fp16 backbone, 3de7f25):
all kernels correct; conv1d_prefill 25.89x, conv1d_decode 7.82x, gdn_prefill 4.41x, gdn_decode 4.83x,
gated_rmsnorm 7.48x; prefill_b1_t4096 7.04x (361 ms), prefill_b8_t512 7.17x (318 ms), decode_b1_ctx4096 5.69x
(7.78 ms/step); decode_b64_ctx1024: baseline OOM.
