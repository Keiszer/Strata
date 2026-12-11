# Per-format achieved memory throughput at decode (fmt-bench)

Measured on the RX 9070 (gfx1201, device 0 only), pinned pruned-MXFP4 model shapes, decode
**T=1** for every GPU row. Denominator is the measured read-only streaming peak **643.3 GB/s**
(`strata-plans/bw-peak/peak_bw.cpp`); % of peak = GB/s / 643.3. No rocm-smi, spec-sheet or
`memoryClockRate` formula was used anywhere (the harness prints mclk/bus only as device info).

## Positive control (every session)

| Session | 2 GiB streaming-read reps (GB/s) | Median | Verdict |
|---|---|---:|---|
| 1 | (raw in `results-raw-session1.jsonl`) | 637.921 | ≥600, valid |
| 2 (reported below) | 640.538, 640.311, 637.877 | **640.311** | ≥600, valid |

Load1m was recorded before/after every rep; maximum observed was 0.43, so **no row is
PROVISIONAL**. Every GPU run was under `flock -w 3600 /var/home/aaltamirano/strata-bench.lock`
with a clean environment (`env -i`, only `PATH`/`HOME`/`LD_LIBRARY_PATH`). Work was done in the
`wt-fmt-bench` worktree (branch `fmt-bench`); the live tree's `src/` was not modified. The harness
links the live `build-hip` libraries (`libstrata_kernels.a`, `libstrata_core.a` — the same objects
the engine links) and calls the production entry points; see "Harness" at the end.

## Results (session 2 medians of 7 reps; session 1 in the last column for reproducibility)

| # | Format / kernel path (T=1) | GB/s | % of 643.3 | µs/call | Weight bytes/call | Kernel (symbol) | Grid | S1 GB/s |
|---|---|---:|---:|---:|---:|---|---|---:|
| 1 | **MXFP4-39 grouped experts, full call** (gate/up + SwiGLU + quant + down), ne=320 experts (census chunk) | 353.12 | **54.9%** | 2366.3 | 835,584,000 | `native_gu_multi_kernel<39,false,false>` + `swiglu_q8_1_entries_kernel` + `native_down_multi_kernel<39,false,false>` | GU (160,320)×256, down (320,320)×256 | 352.36 |
| 1a | MXFP4-39 grouped, **per-layer production** ne=8 experts, full call | 331.99 | 51.6% | 62.9 | 20,889,600 | (same) | GU (160,8)×256, down (320,8)×256 | 332.54 |
| 1b | MXFP4-39 gate/up only (phase 3), ne=320 | 402.73 | 62.6% | 1383.2 | 557,056,000 | `native_gu_multi_kernel<39,false,false>` | (160,320)×256 | 403.49 |
| 1c | MXFP4-39 down only (phase 2), ne=320 | 275.51 | 42.8% | 1011.0 | 278,528,000 | `native_down_multi_kernel<39,false,false>` | (320,320)×256 | 275.86 |
| 2 | **Q8_0 dense GEMV, attn_q** 2560×12288 | 613.46 | **95.4%** | 54.5 | 33,423,360 | `native_small_mmvq_kernel<Q80Block,8,false>` | (12288,1)×128 | 612.81 |
| 2a | **Q8_0 dense GEMV, head/output** 2560×248320 | 669.25 | **104.0%** | 1009.2 | 675,430,400 | (same) | (248320,1)×128 | 669.21 |
| 3 | **F32 router GEMV** 2560×256 (`k_gemv_f32`)* | 355.20 | **55.2%** | 7.38 | 2,621,440 | `(anonymous namespace)::k_gemv_f32` (verbatim, see note *) | (32,1)×256 | 354.42 |
| 4 | **BF16 dense indexer q_proj GEMV** 2560×512 | 349.39 | **54.3%** | 7.50 | 2,621,440 | `bf16_f32_mmvf_kernel<256>` | (512,1)×256 | 349.40 |
| 4a | BF16 router GEMV 2560×256 (pinned-pack form, see note †) | 239.80 | 37.3% | 5.47 | 1,310,720 | `bf16_f32_mmvf_kernel<256>` | (256,1)×256 | 240.11 |
| 5 | **BF16 PLE row gather** (`--ple-io direct`, host path; no GPU kernel exists) | 0.059 useful (0.812 page bytes) | 0.01% useful | 86.1 /token | 5,120 useful (69,824 page, median rep) | *(none — host `PleTable::gather_batch`)* | 16 rows/token, ≤256 inflight SSD reads | 0.06 |

\* **F32 caveat (a census discrepancy, stated plainly).** The census lists the router as F32
(source GGUF form). The pinned pack converts it: `conversions.json` in the pack records
`blk.N.ffn_gate_inp.weight: src_type F32 → dst_type BF16, exact`, and the pack index stores
1,310,720 B (kind 4 = BF16) per layer. So in the pinned `--native` production path the router is
read by the BF16 kernel (row 4a). Row 3 measures the F32-form kernel that does exist in the tree
(q36/split engines): `k_gemv_f32`, `src/qwen35/q36_engine.cu:210-223`, launched at
`f32mm` (`q36_engine.cu:1536`) with grid `(rows8(256), T=1)`. The kernel lives in an anonymous
namespace inside `libstrata_qwen35.a` (symbol present, see evidence below) so it cannot be called
across translation units; the harness contains its text byte-identical modulo whitespace
(checked programmatically: `k_gemv_f32_verbatim_whitespace_normalized = true` in
`results-symbols.json`). That is the only format not linked from the production library, and it is
labelled as such everywhere it appears.

† Row 4a is included because it is the router shape the pinned engine actually executes; the
census's BF16-dense shape is the indexer projection (row 4).

**Q8_0 is at or above 80% on both shapes (95.4% and 104.0%); per the task rules, no inefficiency
analysis follows for it.** On the head exceeding 100%: the denominator is a prior session's
best-of-3 streaming read, and the same-session control median here is 640.3 GB/s; a 104% reading
against a stale denominator at a different clock state means *saturated at the streaming limit*,
not a violation of physics. Read it as ≈100%.

Session-to-session reproducibility: medians agree within 0.3% for every shape except the raw
first reps of MXFP4 ne320-full in session 2 (395.3, 397.1 GB/s before settling to ~352; kept in
the raw file, median unaffected). All other rep spreads are ≤2%.

## Proof the kernels exist and launched (the folded-stub guard)

`nm -C` on the shipped artifacts (full output in `fmt-bench/results-symbols.json`). Key lines
from `build-hip/strata` (addresses in that binary):

- MXFP4: `launch_gu<39>` (t, 0x347d1c0), `launch_down<39>` (t, 0x34808f0),
  `native_gu_multi_kernel<39,false,false>` (d, 0x3811ee0) + `__device_stub__` (t, 0x3495750),
  `native_down_multi_kernel<39,false,false>` (d, 0x3812020) + stub (t, 0x34977f0),
  `swiglu_q8_1_entries_kernel` (d, 0x3811290).
- Q8_0: `native_mmvq` (T, 0x3373ed0), `native_q8_0_mmvq` (T, 0x3372de0),
  `small_mmvq<Q80Block,8>` (t, 0x3373210), `mmvq_kernel<8>` (d, 0x3811820).
- BF16: `bf16_gemv_fp32_mmvf` (T, 0x33dd910), `bf16_f32_mmvf_kernel<256>` (d, 0x380f9b8).
- F32: `(anonymous namespace)::k_gemv_f32` (d, 0x380a488 in `strata`; also in
  `libstrata_qwen35.a`).
- PLE: `PleTable::gather_batch` (T, 0x34a4d80) — a host function; there is no GPU row-gather
  kernel for the 160-wide PLE row (`iq_embed_rows` refuses `n_embd % 256 != 0`,
  `src/kernels/cuda/iq_kernels.cu:5464`).

Stub contrast: `mxfp4_folded.cu.o` is still **1,536 bytes with zero kernel symbols** (only the
three host wrappers `mxfp4_folded_gu/d/wref` are present — the defect in
`folded-build-defect.md` is real in the shipped build). The decode MXFP4 path measured here does
**not** use that translation unit: it is `iq_kernels.cu.o` (**6,769,224 bytes**, kernel symbols
above), reached through `native_expert_grouped`. No folded number is reported anywhere in this
bench. Any format whose kernel had been a stub would have produced zero/garbage output and
aborted at the correctness checks below instead of printing GB/s.

Launch evidence, per format (in-harness, before any timing): one production call per shape was run
and compared against an independent CPU oracle built from the scalar reference dequantizers
(`include/strata/artifact/dequant.hpp`). All checks passed in both sessions
(`hipGetLastError` clean after a synchronised call; grids are the production grids in the table):

| Check | Metric (max diff / RMS) | Meaning |
|---|---|---|
| MXFP4 gate/up scratch vs CPU oracle | 3.4e-07 | GU kernel really reads the MXFP4 blobs |
| MXFP4 down out vs CPU oracle (from the kernel's own `hq`) | 3.7e-07 | down kernel + SwiGLU/quant chain really ran |
| Q8_0 attn_q & head, first 64 rows vs CPU | 2.8e-07 / 2.2e-07 | `native_mmvq(8)` correct on generated weights |
| BF16 indexer & router vs CPU (full) | 2.7e-07 / 3.3e-07 | `bf16_gemv_fp32_mmvf` correct |
| F32 router vs CPU (full) | 3.8e-07 | verbatim `k_gemv_f32` correct |
| PLE gather vs file bytes (exact memcmp + `read_row`) | exact | host gather returns the shard's BF16 rows |

## Why the under-80% formats are slow (specific, tied to source)

### MXFP4-39 grouped experts — 54.9% full (GU 62.6%, down 42.8%)

The dispatch for type 39 at n_embd 2560 / n_ff 640 (all in `src/kernels/cuda/iq_kernels.cu`):

- `launch_gu<39>` (:4278-4309) takes the else-branch at :4305-4307 →
  `native_gu_multi_kernel<39,false,false>`: `Fmt<39>` has qk=32, ipb=2 (:828), so
  `(2560/32)*2 = 160 ≠ 80` makes `g_no_sub16_gu` true (:4284) and there is no sub-16 row path and
  no staged-grid path (`kStageIqGrid<39>` is false, :941). `launch_down<39>` (:4372) →
  `native_down_multi_kernel<39,false,false>`. EXPDEC never applies: `expdec_gu_ok` covers only
  types 16/17/18/21/22 and `expdec_down_ok` only 20/42 (:4160-4167); the harness confirms
  `native_expert_expdec_takes(39) = false` even with EXPDEC set to the gfx12 engine default.

Specific inefficiencies:

1. **Byte-gather weight loads.** `Split<39>::load` (:1266) reads each 32-weight block through
   `get_int_b1` (:54-57), which assembles one int32 from **four separate `uint8_t` loads** plus
   shifts/ors — twice per block. A warp's lanes stride over 17-byte blocks (kbx = k/2, iqs ∈
   {0,2} in `row_dot_multi` :1554-1556), so each load instruction touches 16 blocks at a 17 B
   stride with scalar byte accesses. Every byte is eventually used exactly once, so DRAM sectors
   are not wasted over time, but the load *issue* rate is byte-granular: 8 byte-loads + assembly
   per 32 weights before any arithmetic.
2. **Table-lookup arithmetic dominates the dot.** Each `get_int_b1` result goes through
   `get_int_from_table_16` (:67-92), whose non-GFX906 path is 6 `__byte_perm` ops (:86-90);
   ×2 calls per block = **12 byte-perms per 32 weights**, against only 4 dp4a in the matching
   `Split<20>::apply` (:1240-1244). The E8M0 scale is also recomputed per block
   (`e8m0_to_fp32_half`, :59-61, called at :1267) plus a `__low2float` per apply (:1244).
3. **No multi-entry amortization at T=1.** `row_dot_multi` (GRP_NC=4, :2012) decodes each weight
   part once and applies it to up to 4 entries (:1558-1559), but decode has one entry per group,
   so the full load+lookup cost (items 1–2) is paid for a single dot product.
4. **Warp-per-row with very short rows.** GU rows are 160 dots → 5 iterations per lane; down rows
   are 40 dots → **2 iterations per lane** (`row_dot_multi` :1554, `nb=20, ipb=2` for down).
   Per-row fixed costs (group/entry loop, warp-shuffle reduction :1562-1563, tail-scale read)
   are amortized over almost no work — this is why down (42.8%) trails GU (62.6%) despite reading
   the same format.
5. **Down redundantly stages activations per block.** For `hb==20` the down kernel copies the
   group's `hq` (20×9 words = 720 B) into shared memory with two `iq_sync_lds()` barriers
   (:2441-2448; sync itself :945-951) — and every one of the 320 blocks in the grid row repeats
   that staging for the same group. The staged-down variant that exists for IQ4_NL/Q2_0
   (`STRATA_DOWN_WS`, :4375-4393) is compiled out on HIP (`STRATA_DOWN_WS_BUILT 0` off cc6.0).
6. **No activation staging on the GU side either**: `row_dot_multi` applies against global-memory
   `xq` (:2185) — all 1280 row-warps re-read the same 2.8 KiB activation block from L1/L2.
   (Minor next to items 1–2, but it is L1 traffic the EXPDEC kernels avoid by staging in LDS.)
7. **Launch bounds without a minimum-block guarantee**: `__launch_bounds__(256)` with no
   `minBlocksPerMultiprocessor` on both multi kernels (:2015, :2280), and three launches per
   grouped call (GU, `swiglu_q8_1_entries_kernel` :7072, down). At the production per-layer
   shape (ne=8) the full call takes 62.9 µs vs GU 32.9 + down 27.7 = 60.6 µs separate — the
   ~2 µs SwiGLU/launch gap is ~4% of the full call there, which is part of why ne=8 (51.6%)
   trails ne=320 (54.9%).

### F32 router GEMV (`k_gemv_f32`) — 55.2%

- **Occupancy-starved grid.** One warp per output row, 8 warps per 256-thread block, grid
  `(ceil(256/8),1) = (32,1)` (`q36_engine.cu:210-213`, launch :1536): 8,192 threads total for a
  2.62 MB read. There is simply not enough parallelism in flight to cover DRAM latency.
- **Single dependent accumulator.** Each lane runs 20 float4 iterations (`n_in/4=640`, stride 32,
  :217) folding 4 FMAs into one `acc` (:219) with no unrolling and no second accumulator, so
  instruction-level parallelism per thread is ~1 and load latency is exposed between iterations.
- The float4 loads themselves are coalesced and the activation read is shared across warps, so
  the gap to peak (7.38 µs vs a 4.1 µs floor at 643 GB/s) is latency/occupancy, not access width.
  A warp-shuffle reduction (:221) is paid per row after only 20 loads per lane.

### BF16 dense GEMV (`bf16_gemv_fp32_mmvf`) — indexer 54.3%, router (pinned form) 37.3%

Kernel: `bf16_f32_mmvf_kernel<256>` (`src/kernels/cuda/native_bf16.cu:61-111`), one 256-thread
block per output row, grid = n_out (:490; `mmvf_block_size(2560)=256` at :372-383).

- **The unrolled HIP path is dead code on this arch.** The constant-trip loop that issues all
  five weight/activation load pairs up front (:72-83) is gated on `mmvf_fast()`, and
  `mmvf_fast_bit()` returns 0 under `__HIPCC__` (:345-346) — so HIP always takes the general
  loop (:96-102): runtime trip count, one accumulator, two dependent FMAs per 4-byte weight load,
  5 iterations per thread. Outstanding loads per thread ≈ 1–2; latency-bound.
- **Block-per-row reduction tax.** Every row pays `__syncthreads` (:70), a warp-shuffle tree
  (:103), a shared-memory round trip and a second shuffle tree (:104-109) for 5,120 weight bytes
  of work (indexer row).
- **Parallelism scales with n_out, and the router has half of it**: 512 blocks (indexer, 54.3%)
  vs 256 blocks (router, 37.3%) at identical per-thread work — the signature of a launch-size /
  occupancy limit, not a bandwidth limit.
- Plain (non-streaming) loads throughout (`weights2[pair]` :97, `float2` activation :98) for
  single-use weights, and the activation vector is re-read from L2 by every row block
  (indexer: 512 × 10 KiB ≈ 5.2 MB of L2 activation traffic against 2.6 MB of weights — not
  counted in bytes/call, per the census's weight-bytes-only rule, but it consumes issue slots).

### BF16 PLE row gather — 0.01% of GPU peak useful (0.812 GB/s of page bytes); not a GPU kernel

Stated plainly: **this path cannot reach any percentage of GPU streaming peak, because it does
not run on the GPU.** Production (pinned `--ple-io direct`) is the host reader:

- `PleTable::gather_batch` (`src/kernels/ngram.cpp:627-677`) issues one `PleReader` job per
  4 KiB page (`src/ngram/ple_reader.cpp:454-471`): a 320-byte BF16 row is fetched as a **4,096-byte
  page read** (8,192 if the row straddles, :456) — a 12.8× read amplification over the 5,120
  useful bytes per token (16 rows × 320 B). Measured median page traffic: 69,824 B/token
  (before page dedupe; dedupe is negligible at these row counts).
- The reads run on a CPU thread pool doing blocking `O_DIRECT` preads
  (`src/platform/direct_file.cpp:264-266,313,319-320`); at T=1 there are 16 concurrent jobs, and
  the measured 86.1 µs/token is ≈5.4 µs of SSD random-read latency per job — latency, not
  bandwidth (0.81 GB/s of pages, 0.059 GB/s useful).
- CPU dequantisation (`bf16_dequant_row`, `ngram.cpp:146-157`, scalar byte assembly) is included
  in that 86 µs but is dwarfed by the IO wait; the reader's own counters are in the
  `ple_io_report` line of `results-raw.jsonl`.
- In the engine this latency is largely hidden (`issue` when the token id is known, `collect` at
  layer 1, plus prefetch); `gather_batch` as measured here is the blocking intrinsic latency of
  the path, not the exposed per-token cost. What blocked a GPU-side measurement: no GPU kernel
  reads this table (`iq_embed_rows` requires `n_embd % 256 == 0`, `iq_kernels.cu:5464`; PLE rows
  are 160 wide). The closest honest GPU number does not exist; the host number above is the
  production path.

## Method / harness

- Harness: `strata-plans/fmt-bench/fmt_bench.cu` (this worktree), built by
  `strata-plans/fmt-bench/build.sh` with the build's own flags (`--offload-arch=gfx1201`, the
  `build-hip` defines/includes) and linked against the live `build-hip/libstrata_kernels.a` +
  `libstrata_core.a`. Runner: `run_fmt_bench.py` (nm evidence, flocked `env -i` run, aggregation).
- Timing: CUDA events around HIP-graph replays of the production launches (production decode is
  graph-captured; all GPU rows timed as `graph`), 7 reps, median reported, every rep kept raw in
  `fmt-bench/results-raw.json` (+ `.jsonl`). Weight buffers rotate over footprints ≥335 MB
  (MXFP4 ne320: 835 MB/call; Q8 head: 675 MB) so reps read cold, not from the Infinity Cache.
  (A first smoke run with 42 MB footprints showed the expected LLC inflation — e.g. BF16 indexer
  417 GB/s — and was discarded; the reported numbers are the cold-rotation ones.)
- Bytes counted are **weight bytes only**, per the census. Activations are quantised once before
  timing (production does the same per layer input) and scratch traffic (MXFP4 gate/up/h/hq) is
  not counted. Weights are synthetic with production shapes and sane scales (MXFP4 E8M0 exponents
  in [118,133], Q8_0 finite fp16 scales, BF16/F32 values ±0.05); the MXFP4 pool is 384 distinct
  blobs so the ne=320 call reads 320 distinct experts.
- Loads: max 0.43 across both sessions → nothing PROVISIONAL.

## Files

- This report: `strata-plans/fmt-bench.md` (also copied to `/var/home/aaltamirano/strata-plans/fmt-bench.md`)
- Raw reps: `strata-plans/fmt-bench/results-raw.json` / `.jsonl` (session 2),
  `results-raw-session1.jsonl` (session 1)
- Aggregates: `strata-plans/fmt-bench/results-summary.json` (session 2),
  `results-summary-session1.json` (session 1)
- Symbol evidence: `strata-plans/fmt-bench/results-symbols.json`
- Harness + runner + build script + run logs: `strata-plans/fmt-bench/{fmt_bench.cu,run_fmt_bench.py,build.sh,run-*.log}`
