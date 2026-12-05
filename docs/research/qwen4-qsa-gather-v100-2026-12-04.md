# Qwen4-35B-A3B long-context prefill on the home box: QSA by gather (2026-12-04)

First run on the home box. Patch: `third_party/patches/0009-qwen4exp-QSA-attention-over-the-gathered-selection.patch`.
Later the same day: patches 0010 (a row-list attention kernel for Volta) and 0011, section 6. They supersede
0009 as the fast path; 0011 applies on top of 0009 and 0010.

**This patch is not like 0001–0008.** It is a model-graph change (`src/models/qwen4exp.cpp`, `models.h`), not an
sm_70 kernel, and it applies to llama.cpp **`fb8774a`** (2026-12-04), not to the base of 0001–0008
(`bench/LLAMA_COMMIT`). 0001–0008 do **not** apply to `fb8774a`: all eight fail `git apply --check`. They were
not rebased.

Hardware: 4× **Tesla V100-PCIE-32GB** behind PCIe switches, 250 W limit (draw during prefill ≈ 430–450 W for
all four), driver 580.178.04, Ubuntu's CUDA 12.4.131 toolkit (not the 12.8 the rest of this repo assumes), host
compiler g++ 13.4, 2× Xeon E5-2660 v3. Model: `unsloth/Qwen4-35B-A3B-GGUF` Q8_0, `-ngl 999 -fa on`, layer split
across the 4 cards. Cores 64 °C max, no thermal throttle flags.

## 1. Where the time goes upstream

Model layout (GGUF metadata): 41 blocks, D = 256, 16 Q heads, 2 K/V heads; every 4th block plus the last is a
sparse-attention ("QSA") layer, 11 in all, the rest are linear (gated delta net). A QSA layer scores pooled
indexer keys and keeps `indexer.top_k` = 2048 cells plus an incomplete tail of up to 3, so **each token attends to
at most 2051 cells**.

`build_qsa_sel` turns that selection into a `[n_kv, n_tokens]` mask and `build_attn_qsa` runs dense flash
attention over the whole cache. `nvprof --print-gpu-summary`, `llama-bench -p N -n 0 -r 1`:

| prompt | tokens/s (no profiler) | `flash_attn_ext_f16<256,256,8,8>` | next |
| --- | --- | --- | --- |
| 16 384 | 2238 | 36.6 % (6.9 s, 320 calls, 21.6 ms avg) | memcpy HtoD 27.4 %, `mul_mat_q` 13.7 % |
| 131 072 | 563 | **86.7 %** (439 s, 2560 calls, 171.6 ms avg) | `mul_mat_q` 4.1 %, memcpy HtoD 1.8 % |

So the long-context cost is the D = 256 MMA kernel doing work that the mask then discards. A faster D = 256
tile config (0003, PR #27997) would scale this term down; it would not change its growth with depth.

## 2. The change

`LLAMA_QSA_GATHER=1`: gather K and V of the selected cells per token (`get_rows` on the cache viewed as
`[D·n_head_kv, n_kv]`), then `mul_mat` → scale → add dead-slot mask → `soft_max` → `mul_mat`. Each Q head is
placed in its own K/V head's slice of the 512-wide cell row (zeros elsewhere), so one batched matmul covers
both GQA groups. Dead slots (invisible pools, the `n_kv` sentinel) read cell 0 and get −1e9. Off by default.
Needs flash attention on (untransposed V cache) and one stream.

It does write `[n_sel, n_head, n_tokens]` scores to global memory. That is n_sel × N, not the N × N matrix the
invariant is about, but it is plain ops, not a fused kernel.

## 3. Results

`llama-bench`, tokens/s, 1 repetition each:

| prompt | upstream | gather |
| --- | --- | --- |
| 16 384 | 2238 | 1495 |
| 65 536 | not run | 1550 |
| 131 072 | 563 | 1532 |

`-ub 256` 1335, `-ub 1024` 1663 at 65 536 (default 512: 1550).

`llama-server -c 1048576 -np 1`, real prompts (source files of two private repositories):

| prompt tokens | prefill tokens/s | prefill time | decode tokens/s at that depth |
| --- | --- | --- | --- |
| 101 385 (upstream) | 692 | 146 s | 48 |
| 101 385 | 1515 | 67 s | 51 |
| 209 356 | 1492 | 140 s | 52 |
| 426 212 | 1409 | 302 s | 48 |
| 957 956 | 1234 | 776 s | 38 |
| 996 500 | 1221 | 816 s | 37 |

Upstream at 426 212 tokens was stopped after 8 minutes without finishing the prefill (not a clean measurement:
the server was restarted by mistake).

Retrieval check at every size with the patch (three passphrases planted at 10 / 50 / 90 % of the prompt, asked
for with their file paths): 3 of 3 with correct paths at 101k, 426k and 958k.

**Slower below about 35k tokens**, where the dense pass is cheap. Switching by depth (dense below N cells,
gather above) was tried and came out *slower* than plain gather (837 vs 1532 at 131 072 with N = 32 768;
903 vs 1550 at 65 536 with N = 4096). Not understood; not in the patch.

## 4. Correctness

No bit-level reference was run. What was done: same 40k-token prompt (41 700 tokens), greedy decoding, token
log-probabilities from the server, three builds/modes:

| pair | identical greedy prefix | mean \|Δ logprob\| on it | first-token top-1 logprob |
| --- | --- | --- | --- |
| upstream `-fa on` vs upstream `-fa off` | 4 tokens | 0.094 | −0.240 vs −0.302 |
| upstream `-fa on` vs gather | 4 tokens | 0.052 | −0.240 vs −0.283 |
| upstream `-fa off` vs gather | 21 tokens | 0.023 | −0.302 vs −0.283 |

At 101 385 tokens, upstream `-fa on` vs gather: identical first 92 tokens, mean 0.006, max 0.126, then a split
at a near-tie (−1.107 vs −1.062).

Reading: the gather path sits inside the spread between upstream's own two attention implementations, closer
to the F32 one, as expected since it computes in F32. This is evidence, not proof. Not run: `test-backend-ops`,
perplexity, quantized KV cache, more than one stream, the MTP head.

## 5. What is left on the table

`nvprof` with the patch, 131 072 tokens (156 s of GPU time, was 507 s):

| kernel | share |
| --- | --- |
| `k_get_rows_float<__half, float>` (the K/V gather, F16 → F32) | 19.5 % |
| `gemmSN_TN_kernel<float, 128, 16, …>` (cuBLAS small-N gemm, no tensor cores) | 18.2 % |
| `cpy_scalar_transpose<float>` (V transpose) | 13.5 % |
| `mul_mat_q<Q8_0, 16>` (MoE) | 13.3 % |
| memcpy HtoD | 5.7 % |

About half of what remains is the gather path's own plumbing: an F32 gather, a transpose copy, and a skinny
gemm that never reaches the tensor cores. A fused kernel that reads the selected K/V rows in F16 and does both
products with `mma.m8n8k4` is the candidate for this repo. Not designed, not measured.

The four cards are never busy together (layer split is a pipeline): ≈ 440 W of a possible 1000 W.

## 6. Row-list kernel for Volta (same day, later): patches 0010 and 0011

Section 5 proposed a fused kernel for the selected rows. Before writing one: llama.cpp already has the operation,
`ggml_flash_attn_ext_rows` (each q slice attends to its own list of K/V rows), but in the CUDA backend "only the
MMA and vec kernels read K/V through kv_rows", and the dispatch requires `turing_mma_available`. On sm_70 the op is
unsupported and the scheduler runs it on the CPU. `test-backend-ops -o FLASH_ATTN_EXT -b CUDA0` on a V100 at
`fb8774a`: all 110 `kv_rows` cases are "not supported". Even with the gate lifted, one query per slice with
GQA 8 would be an 8 column MMA instance, which Volta does not have.

**0010** adds `ggml/src/ggml-cuda/fattn-rows.cu` for that case on GPUs without the Turing MMA kernel:
F16 K/V, D = 64/128/256, mask without a head dimension, no sinks, bias or softcap.

- One block per (slice, K/V head, query, group of ≤ 8 Q heads, part of the list), 8 warps. A warp reads one
  listed row with coalesced loads, lane l owns D/32 values; scores, weights and the V sum are FP32.
- **No tensor cores, on purpose.** Per query the arithmetic is 2 × n_sel × D × 8 FMAs against reading
  2 × n_sel × D FP16 values per K/V head; the kernel is bound by the row reads. Whether an `m8n8k4` version
  would be faster was not measured.
- A block leaves its part of the softmax unnormalized (max, sum, weighted V sum) and a second small kernel
  combines the parts exactly. Few queries (single-token decode: 2) → up to 32 parts so the GPU is filled;
  prefill → 1 part. Without the split, decode at 42k tokens was 40.7 tokens/s (upstream 53.7); with it 53.6.
- The 8 warps add their V sums in a fixed order (an `atomicAdd` version was replaced).
- **It writes scores to global scratch**: n_sel × 8 floats per block (the list length, not N × N). This is the
  two-pass alternative to rescaling an online softmax per row; an online version was not tried.
- Static report, CUDA 12.4 `--ptxas-options=-v`, sm_70 (compiled outside the CMake build with `-O3
  -use_fast_math`, so without the build's FA defines): `flash_attn_ext_rows_f16<256>` 117 registers, 9216 B
  smem, 0 B spill; `<128>` 84 registers, 5120 B, 0 spill; `<64>` 62 registers, 3072 B, 0 spill;
  `flash_attn_ext_rows_combine` 46 registers, 0 spill.

Correctness, V100, against the CPU backend: `test-backend-ops -o FLASH_ATTN_EXT -b CUDA0` 4499 → 4550 OK,
0 failures. 51 `kv_rows` cases now run: the 48 existing ones this kernel accepts plus 3 added in the patch
(512 slices × 1 query × 2304 rows over 131 072 cells; the same with 1 slice; D = 128, GQA 4, 37 slices with an
empty slice). 62 stay unsupported (BF16/Q8_0 K/V, D = 96/512).

**0011** routes the QSA layers of Qwen4 through the op with `LLAMA_QSA_GATHER=2`: every token is its own slice,
dead slots become padding (row −1, −inf mask), the list is padded to a multiple of 256.

`llama-bench`, 4× V100, tokens/s:

| prompt | upstream | mode 1 (0009, plain ops) | mode 2 (0010 + 0011) |
| --- | --- | --- | --- |
| 512 | 2072 | not run | 1974 |
| 4 096 | 3462 | not run | 2624 |
| 16 384 | 2245 | 1493 | 2749 |
| 131 072 | 563 | 1531 | 2565 |
| tg128, short context | 75 | not run | 69 |

`llama-server -c 1048576`, mode 2: 2448 tokens/s at 21k, 2225 at 426k (192 s), 1822 at 958k (526 s; mode 1:
776 s). Decode at depth: 53.6 at 42k, 51.3 at 101k (upstream 53.7 / 47.7), 49.9 at 426k, 39.0 at 958k.
Retrieval (section 3) 3 of 3 with paths at 21k, 426k and 958k.

`nvprof`, mode 2, 131 072 tokens: 86 s of GPU time (upstream 507 s, mode 1 156 s).

| kernel | share |
| --- | --- |
| `mul_mat_q<Q8_0, 16>` (MoE; dp4a on Volta) | 24.0 % |
| `flash_attn_ext_rows_f16<256>` (4.7 ms per call) | 14.0 % |
| memcpy HtoD (not identified) | 10.4 % |
| `gated_delta_net_cuda` | 4.2 % |

**Open problems.**

1. Below about 10k tokens and for decode on a short context upstream is faster (table). The cost is the
   small ops that build the selection (`get_rows`, casts, concat, per QSA layer), not the kernel.
2. Modes 1 and 2 are not reproducible from run to run; upstream is bit-identical. Same 101 385-token prompt,
   greedy, first-token log-probability: upstream −0.2214 twice; mode 1 −0.2299, −0.2333; mode 2 −0.219, −0.194,
   −0.256 (with `atomicAdd`), −0.2203, −0.2719 (fixed order). The second token flips between two candidates about
   0.3 apart. Fixing the summation order in the kernel did not remove it. Suspected: `ggml_top_k` returns the
   selection unordered, so the list order changes between runs, and the discrete top-k selection of later layers
   amplifies rounding. Not confirmed. The kernel itself matches the CPU reference at the model shape (above).
3. Switching by depth is still unexplained (section 3).

**0001–0008 against `fb8774a`** (checked in the source and by running the suite):

- 0001: the Volta small-batch abort no longer reproduces; the upstream FLASH_ATTN_EXT suite passes on the V100.
- 0003: upstream. PR #27997 merged 2026-11-11; `ggml_cuda_fattn_mma_get_config_volta` has D = 256 rows for
  32 and 64 columns.
- 0008: not upstream. `mmq-few` is Ampere and newer (`ggml_cuda_mmq_few_min_ncols` returns 0 without
  `ampere_mma_available`). Quantized matmul is now the largest term here, at prefill batch sizes that 0008
  does not cover.
- 0002, 0004–0007: not checked one by one. The code around them changed (rows-only F16 conversion, new vec
  dispatch); each needs re-measuring.
