# Qwen4-35B-A3B long-context prefill on the home box: QSA by gather (2026-12-04)

First run on the home box. Patch: `third_party/patches/0009-qwen4exp-QSA-attention-over-the-gathered-selection.patch`.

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
