# Qwen4-35B-A3B long-context prefill on the home box: QSA by gather (2026-12-04)

First run on the home box. Patch: `third_party/patches/0009-qwen4exp-QSA-attention-over-the-gathered-selection.patch`.
Later the same day: patches 0010 (a row-list attention kernel for Volta) and 0011, section 6. They supersede
0009 as the fast path; 0011 applies on top of 0009 and 0010.
2026-12-05: patches 0012 (switch by depth) and 0013 (sorted top-k output), section 7. They close open
problems 1–3 of section 6.
Same day, later: patch 0014 (stream rotation), section 8: the four cards were taking turns.
Same day, evening: patch 0015 (MoE expert matmul on the FP16 tensor cores), section 9.
Same day, night: patch 0016 (QSA pool mask as two bounds per token), section 10: why prefill slowed down with depth.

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

## 7. Switch by depth and reproducible output (2026-12-05): patches 0012 and 0013

Both apply on top of 0009–0011 at `fb8774a`.

**0012, `LLAMA_QSA_GATHER_MIN=N`: dense below N cached cells, the chosen path above** (open problems 1 and 3).

The first attempt (compare `n_kv` with N in the graph builder) was slower than either path: 837 against 1532
tokens/s at 128K. Cause, found by timing every ubatch and confirmed by the fix: the compute buffers are reserved
once, for the worst-case graph, and that graph took the row-list path (its cache is full). Dense graphs then have
another topology and grow with every ubatch, so the scheduler re-planned on every one, about 130 ms each, in both
phases. No extra `cudaMalloc`; the time shows up in `cudaStreamSynchronize` (16.6 s against 0.7 s at 65 536
tokens). The patch makes the path a phase: a real graph may change it, the context then reserves again for the
worst case of the new path and rebuilds the graph, and reserve graphs follow the phase.

`llama-bench`, 4× V100, tokens/s (upstream / mode 2 / mode 2 with the switch at 8192; `*` = switch at 12 288):

| prompt | upstream | mode 2 | with the switch |
| --- | --- | --- | --- |
| 512 | 2072 | 1974 | 2035* |
| 4 096 | 3462 | 2624 | 3439* |
| 8 192 | 3053 | 2709 | 2858 |
| 16 384 | 2245 | 2749 | 2831 |
| 32 768 | 1650 | 2750 | 2791 |
| 65 536 | 1021 | 2704 | 2682* |
| 131 072 | 563 | 2565 | 2591* |
| tg128, short context | 75 | 69 | 74* |

`llama-server -c 1048576`, switch at 8192: retrieval (section 3) 3 of 3 with paths at 21K, 42K, 426K and 958K.
426K prefill 2214 tokens/s with the switch, 2223 without (same conditions, one run each); 958K 1784 (one run,
see the cold-load note below; 1822 without the switch on 12-04). "graph reallocs" stays 0. At 101K, switch point
0 / 1 / 8192, two prompts per server start: 2530–2567 in all six runs.

Not tested: more than one stream; a context that shrinks below N inside one sequence other than by a new prompt.

**0013, `GGML_CUDA_TOP_K_SORTED=1`: reproducible output with the row lists** (open problem 2).

The suspicion in section 6 was right about the place and wrong about "amplified rounding" being harmless.
`top_k_radix_gather` (`ggml-cuda/top-k.cu`) places the columns above the threshold with `atomicAdd` on a per-row
counter: the set of selected columns is fixed, their order within a row is a race. A mask built from the indices
does not depend on the order, so upstream is bit-identical. Modes 1 and 2 sum over the selected cells in list
order, so they round differently on every run. The patch adds a rank sort of each row after the gather (shared
memory, the columns of a row are distinct), off unless the variable is set.

Same prompt 3 times per server start, greedy, 60 tokens with log-probabilities, mode 2:

| | identical log-probabilities between runs (of 60) | largest difference |
| --- | --- | --- |
| unsorted, 12K and 42K | 0–6; one 42K run diverged after 22 tokens | 0.23 |
| sorted, 12K and 42K | 60 in every pair | 0 |
| sorted, switch at 8192, 42K and 101K | 60 in every pair | 0 |

Prefill at 42K: 2630 / 2624 / 2621 tokens/s sorted, 2639 / 2635 / 2639 unsorted. `test-backend-ops` on a V100
(driver 580.196.07): `-o TOP_K` 534/534 with the variable set and unset, `-o FLASH_ATTN_EXT` 4549/4549.

Not tested: k above 4096 or rows that do not fit in shared memory (left unsorted), more than one stream,
identical output across different prompt histories.

**A measurement trap found on the way: a server that pages the model in from a cold disk stays about 7 % slower.**
426K prefill, same binary and settings: 2041 / 2059 / 2059 / 2070 tokens/s when `llama-server` read the GGUF from
disk itself (after a boot or after `vm.drop_caches=3`), 2204–2231 in seven runs when the files were already in the
page cache at start (restart, or `cat` of the files first). The first comparison of 0012 at 426K mixed the two
states and showed a 7 % loss that is not there. Ruled out: the switch, the driver version (580.178 / 580.196), the
NUMA node of the process (pinned to either node: 2231 / 2204). Mechanism not found. Until it is: read the model
files into the page cache before starting the server, and do not compare a first load after boot with a restart.

## 8. The cards of the pipeline were taking turns: patch 0014 (2026-12-05)

**What the trace showed.** `nvprof --print-gpu-trace`, 16 384-token prefill, mode 2, upstream layer split, `-ub 512`.
Prefill phase 7.13 s: at least one device busy 96 % of the time, each device 24–37 % (2.67 / 2.46 / 2.57 /
1.73 s). Per ubatch the four stages take 86 / 78 / 82 / 55 ms and a new ubatch starts every 186 ms. Pipeline
parallelism is enabled (4 scheduler copies) and the copies between devices are asynchronous.

The "memcpy HtoD, not identified" of sections 5 and 6 is the model load: 120 copies of 272 MB (the expert
tensors), all before the first token. Between devices there are 6 copies of 16 MB per ubatch, staged through
host memory (shown as DtoH + HtoD), 1.6 ms each way.

**Where the scheduler thread waits** (timing prints in `ggml_backend_sched_compute_splits` and around
`ggml_cuda_compute_forward`): the input copies never take more than 2 ms, and `graph_compute_async` returns in
4–6 ms for devices 0, 1 and 3. For device 2 it takes about 150 ms on every ubatch, always inside the same node
near the end of the split (`hc_gate-31`, an ordinary quantized matmul). Device 2 is still waiting for the output
of device 1 at that moment.

**Cause, measured with a standalone program** (one busy stream, an event, launches of a trivial kernel on a
stream that waits for the event; V100, driver 580.196.07, CUDA 12.4):

| streams the launches are spread over (chained by events) | first launch that blocks |
| --- | --- |
| 1 | 1021 |
| 2 or 8, 10 000 or 2500 launches each | 1021 (the first stream fills) |
| 10 × 900 | 7321 |
| 64 × 312 | 7573 |
| 16 × 1000, 20 × 500, 200 × 100 | 8021 |

A stalled stream takes 1021 launches, a device about 7300–8000 over all its streams; then the launch call blocks
until the stream runs. One ubatch of this model is about 1040 launches per device (1400–1570 graph nodes), so
the one thread that feeds all devices stops in the third split, and device 0 gets no new ubatch meanwhile.
These limits are observations on one GPU model and driver, not documented constants.

**0014, `GGML_CUDA_STREAM_ROTATE=N`.** After every N graph nodes the backend records an event on its current
stream, moves to its next stream (the 8 of `GGML_CUDA_MAX_STREAMS`, round robin) and makes it wait for that
event. The order of execution does not change. Not combined with the concurrent events (they fork from stream 0
and are not launched while the rotation is on) or with CUDA graphs. Off by default. A design with one feeder
thread per device was dropped: llama.cpp reuses the graph memory for the next ubatch, so the threads would need
several graphs and split tables alive at once.

`llama-bench -p 16384`, mode 2, tokens/s (upstream split with `-ub 512` / `-ts 10/11/10/11 -ub 1024`):

| N | upstream split, ub 512 | 10/11/10/11, ub 1024 |
| --- | --- | --- |
| 0 | 2580 | 3482 |
| 128 | 3928 | 4261 |
| 256 | 3953 | 4319 |
| 512 | 4211 | 4466 |
| 700 | 3172 | 3649 |
| 900 | 3042 | 3460 |

Above about 600 nodes a stream fills again. Without the patch, two settings already help, because they change
how much is queued on a stalled stream: an even layer split (upstream gives the third device 1540 nodes) and
1024-token ubatches (same number of launches, twice the work).

`llama-server -c 1048576 -ub 1024 -ts 10,11,10,11`, switch at 8192 (0012), sorted top-k (0013), tokens/s:

| prompt | upstream split, ub 512, N = 0 | 10,11,10,11, ub 1024, N = 0 | same, N = 512 |
| --- | --- | --- | --- |
| 21K | 2444 | 3315 | 3942 |
| 42K | 2557 | 3573 | 4651 |
| 101K | 2593 | 3736 | 5421 |
| 426K | 2214 | 3298 | 4998 |
| 958K | 1822 (12-04, no switch) | 2681 | 3997 |

Against upstream llama.cpp at 128K (563 tokens/s, section 3) that is close to 10×. Decode is unchanged (62 tokens/s
at 21K, 48 at 426K, 38.5 at 958K). Memory +1.4 GB per device for N = 512 (a buffer pool and a cuBLAS handle per
stream), +3 GB for ub 1024.

Correctness: greedy, 60 tokens with log-probabilities at 5K / 42K / 101K — N = 512 against N = 0 identical in all
60, three runs with N = 512 identical. Retrieval 3 of 3 with paths at 21K, 426K, 958K. `test-backend-ops` on one
V100 with N = 64: FLASH_ATTN_EXT 4549/4549, TOP_K 534/534, MUL_MAT 2845/2845, MUL_MAT_ID 1099/1099,
GET_ROWS 239/239.

The four cards now draw 639 W on average and 853 W at peak during a 426K prefill (about 410 / 500 W before): the
"440 W of a possible 1000 W" of section 5 was this serial pipeline.

Not tested: other GPUs and drivers, the whole `test-backend-ops` suite with rotation, more than one sequence, a
graph that uses the concurrent events. `nvprof` does not show the overlap: under the profiler the run is serial
again (2573 tokens/s with N = 512).

## 9. MoE expert matmul on the FP16 tensor cores: patch 0015 (2026-12-05)

After 0014 the devices are 78–96 % busy and `mul_mat_q<Q8_0>` is 22 % of GPU time at `-ub 1024`: the three expert
matrices per layer (`MUL_MAT_ID`; 256 experts, 8 per token, 512 × 2048 gate/up and 2048 × 512 down, Q8_0). On sm_70
MMQ runs its dp4a path. The gate/up/GLU fusion is not used there (`fusion.cu` requires the Turing MMA layout), and
upstream's few-row MMQ, which takes ids, is int8 MMA + `cp.async` (Ampere and newer).

**0015** adds `ggml-cuda/mmq-volta-id.cu` and a routing branch, off unless `GGML_CUDA_MMQ_VOLTA_ID=N` (N = minimum
(token, slot) pairs per expert on average). It follows 0008 (P-9) for the Q8_0 decode and the staging of rows
through shared memory, and differs where the MoE form needs it:

- tiles of up to 48 pairs of one expert from `mm_ids_helper`; the activations are converted once per call, not
  gathered: a block copies its tile's tokens from their columns;
- steps of 128 K values (136 bytes per row) with every load of the next step issued before the current step is
  computed (34 + 12 registers per thread hold them);
- one power-of-two scale per activation column, undone when the sums are stored (no per-step scale in the loop);
- a block loops over row groups, so the 4-step rows of the down matrices still give blocks of 16 steps.

One instance, 8 warps and 6 token tiles per block: 167 registers, 0 spill, 0 stack.

**Tensor-core throughput** (`bench/micro/hmma.cu`, V100, FP32 accumulate): one warp issues an `m8n8k4` instruction
every 8.7 cycles with 1, 2, 4 or 8 independent accumulators; 1 / 2 / 4 warps per SM give 13 / 27 / 54 T
multiply-adds/s, 8 to 32 warps the same 54–56 (108–112 TFLOPS). So the rate is set per warp scheduler, not by
dependency chains, and 4 warps per SM that do nothing else saturate it.

**Per call** (`test-backend-ops perf`, ids uniform, µs, MMQ → 0015):

| tokens | 512 × 2048 | 2048 × 512 |
| --- | --- | --- |
| 32 | 353 → 313 | 349 → 310 |
| 64 | 479 → 404 | 484 → 405 |
| 256 | 773 → 511 | 827 → 555 |
| 1024 | 1185 → 662 | 1325 → 808 |

Where the 650 µs of the kernel itself go at 1024 tokens (512 × 2048; development switches, not in the patch): the
loads without any computation take 500 µs (285 MB of weights, and the activations once per row group), the
computation without loads 390 µs, a loop with neither 50–75 µs. It is bound by memory traffic. The first version
(256-value steps, 8 of 17 units loaded ahead) took 694 µs; a lane mapping without the division by 17 is not faster.

**Real ids are skewed.** 400 calls of a 22K-token prefill: median 16 pairs per expert, 11 % of the experts unused
in a call, 10 % above 78, maximum 750. Tiles of 64 or 96 pairs (1.10× and 0.99× the weight bytes instead of 1.23×)
are not faster end to end (101K: 5857 / 5716 and 5677 / 5678 tokens/s against 5897 / 5756 for 48).

**End to end**, `llama-server -c 1048576 -ub 1024 -ts 10,11,10,11`, 0012–0014 on, same binary without / with the
switch, server restarted for each run, tokens/s:

| prompt | off | on | |
| --- | --- | --- | --- |
| 22K | 3813, 3891 | 4156, 4191 | +8 % |
| 44K | 4864, 4751 | 5297, 5374 | +11 % |
| 101K | 5335, 5364 | 5810, 5919 | +10 % |
| 426K | 5017 | 5348 | +7 %, one run each |
| 958K | 3589, 3596; 4112 | 3738, 3743, 3749; 4277 | +4 % within each group |

Decode speed, memory and power are unchanged. Retrieval 3 of 3 with paths in every run.

**Two speeds at 958K: the NUMA node of the process (found later the same evening).** The seven 958K runs fall
into two groups about 14 % apart (five slow, two fast) with either setting; the four cards draw 564–599 W in the
slow runs and 627–636 W in the fast ones. The box has two sockets and all four cards are on node 1; `llama-server`
was started without binding and landed on either node. With `numactl`, 958K prompt, `-ts 10,11,10,11`, tokens/s:

| CPUs | memory | 958K |
| --- | --- | --- |
| node 1 | node 1 | 4246, 4256 |
| node 1 | not bound (first touch on node 1) | 4255 |
| node 0 | node 1 | 3904 |
| node 1 | node 0 | 3647 |
| node 0 | node 0 | 3724, 3725 |

The gap grows with depth (speed per 100K tokens from the server log): 3 % at 100K, 7 % at 400K, 15–27 % from
500K. Bound to node 1, two starts agree within 0.5 % at every depth (958K: 4277, 4269) and the output is
bit-identical to the unbound runs. **Every table in this note was measured unbound**, so numbers from different
server starts carry up to that much chance; comparisons within one start do not. The off / on table above holds:
its 958K rows separate by group. The layer splits measured again on node 1, 2 runs each: `-ts 10,10,11,11` reads
101K at 6095 / 6124, 426K at 5886 / 5900 and 958K at 4364 / 4367 tokens/s against 5916 / 5928, 5591 / 5589 and
4277 / 4269 for `10,11,10,11`. Why host memory on the far node costs more the deeper the prompt, and why the devices
were only 60–70 % busy beyond 500K on the near node: section 10.

**Accuracy** (`bench/micro/mmid_acc.cpp`: the op against a double-precision product of the dequantized weights and
the FP32 activations, model shapes, 256 tokens): NMSE of MMQ 2.9e-5 with normal activations and 1.3e-4 when 0.5 %
of the values are 30× larger; 0015 8.6e-8 to 8.7e-8 in all cases, also with column scales from 1e-3 to 1e3; the CPU
backend 2.9e-5. So the output of a model changes: a greedy 44K run shares 3 of 60 tokens with the MMQ run before
the texts diverge. Two runs with 0015 are identical in all 60 tokens and log-probabilities.

**Tests** (one V100, against the CPU backend): MUL_MAT_ID 1112/1112 with the switch off, on, and on with
`GGML_CUDA_STREAM_ROTATE=64` (1099 before, 13 new Q8_0 cases; the kernel ran 76 times in them, `nvprof`);
MUL_MAT 2845/2845, FLASH_ATTN_EXT 4549/4549, TOP_K 534/534, GET_ROWS 239/239 as before.

Not done: rows that are not a multiple of 32, K not a multiple of 128, other weight types (they stay on MMQ); the
down shape reloads its activations for each row group although they would fit in shared memory; gate, up and down
of a layer each sort the same ids. Not tested: more than one sequence, other models, other GPUs.

## 10. Why prefill slowed down with depth: the pool mask, patch 0016 (2026-12-05)

Measured with the server bound to the devices' NUMA node (section 9) and `-ts 10,10,11,11`.

**What the timing showed.** With prints around the input copies and the compute calls of
`ggml_backend_sched_compute_splits`, a 958K prefill: every GPU split starts each ubatch with a copy from host
memory of one input tensor that grows with the context, 105 MB at 210K cached tokens, 14–17 ms per device. Summed
over the four devices and the waits behind them: 100 ms of a 148 ms ubatch at 210K, 236 of 355 ms near 958K.

**The tensor** is `pool_mask` of the k-pool indexer (`qwen4exp.cpp`, filled by `set_input_kpool` in
`llama-memory-hybrid-idx.cpp`): F16 [n_pool, n_tokens], 0 where a pool of 4 cells is visible to a token and -inf
elsewhere. 2 × n_pool × n_tokens bytes = 490 MB at 958K with 1024-token ubatches, written on the host and copied
to every device for every ubatch. `GGML_OP_LIGHTNING_INDEXER` adds it to the scores. Each of its rows is -inf except
for one run of zeros: the pools of the token's sequence that end before the token.

**0016** adds `ggml_lightning_indexer_range()`: the same op with an I32 tensor [2, n_tokens] in place of the mask,
key i keeps its score if range[0] ≤ i < range[1] and gets -inf otherwise (CPU and CUDA backends; the three CUDA
kernels read the mask only when they store a score). With `LLAMA_QSA_POOL_RANGE=1` qwen4exp builds its pool mask in
that form and `set_input_kpool` writes two bounds per token. Off by default: other backends do not know the form.

`llama-server -c 1048576 -ub 1024 -ts 10,10,11,11`, 0012–0015 on, same binary without / with the switch, tokens/s:

| prompt | off | on | |
| --- | --- | --- | --- |
| 22K | 4508 | 4508 | |
| 101K | 6104, 6117 | 6126, 6141 | +0.4 % |
| 426K | 5846 | 5957 | +2 % |
| 958K | 4345, 4347 | 5025, 5034 | +16 % |

Speed per 100K tokens of the 958K prompt (from the server log), off → on: 6581 → 6620 at 100K, 5073 → 5205 at
500K, 3784 → 4593 at 700K, 2936 → 4113 at 900K. Memory per device after the 958K prompt 2.0–2.1 GB lower (19.0 /
21.7 / 20.0 / 21.3 GB). The output is bit-identical with and without the switch and from run to run (greedy, 44K,
60 tokens with log-probabilities): the op adds 0 or -inf as before. Retrieval 3 of 3 with paths in every run.

Against upstream at 128K (563 tokens/s, section 3) the 101K figure is 10.9×; the 958K prompt, which read at 1822
tokens/s with 0009–0011 alone, now reads at 5030.

**Tests** (one V100, against the CPU backend): LIGHTNING_INDEXER 255/255 (240 before, 15 new cases of the range
form over the tile, vector and 16/64-head paths and three key types), TOP_K 534/534, MUL_MAT_ID 1112/1112,
FLASH_ATTN_EXT 4549/4549, GET_ROWS 239/239.

**What is left at depth.** Over the last third of the 958K prompt the devices are 67–86 % busy (64–69 % before).
The scheduler thread now waits in one place: the copy of the last device's first input waits for that device's
ubatch i−4 (`GGML_SCHED_MAX_COPIES` = 4), i.e. the pipeline is full. The score tensor [n_pool, n_tokens] F32 per
QSA layer (980 MB at 958K) and the top-k over it still grow with the context. No per-kernel profile of a deep
ubatch was taken.
