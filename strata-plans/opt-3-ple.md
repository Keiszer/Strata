# opt-3 — BF16 PLE row gather (the 95.37 GiB `per_layer_token_embd` table)

Verdicts up front:

| Hypothesis | Verdict |
|---|---|
| STEP 0: is PLE on the pure-decode path? | **(a) Yes — always-on main-model work.** Drafting off does not turn it off. |
| H1 read amplification (512 B sector reads / buffered / dedupe) | **PASS for sector reads on bytes (5.3× fewer syscall bytes, 1.18× faster at equal threads); FAIL for buffered pread (cold = no win).** |
| H2 concurrency / latency hiding | **PASS for batch/prefill throughput (pool 16→64: 2.07×); no effect at T=1 (only 16 jobs exist).** Issue-earlier already exists in the engine. |
| H3 GPU 160-wide gather kernel | **Kernel PASS as a prototype (symbol + launch + exact memcmp, 2.94 µs device-resident / 5.67 µs pinned-host per 16-row launch); production deployment FAIL-with-reason — the 95.37 GiB table fits neither VRAM (15.9 GiB) nor RAM (60 GB), and mmap registration pins eagerly.** |

Everything below was measured in `/var/home/aaltamirano/strata-plans/opt3-bench/` against the
real shard on device 0 (`/run/media/system/BigDrive/Strata/models/coder-pruned-mxfp4/Qwen3.8-Flash-Next-Coder-pruned-MXFP4-00003-of-00006.gguf`,
Samsung 9100 PRO NVMe, LOG-SEC=PHY-SEC=512). The live tree `src/` and the live
`build-hip` binary were not modified; the bench links *copies* of the live archives
(`opt3-bench/libs/`). GPU runs were under `flock -w 3600 /var/home/aaltamirano/strata-bench.lock`
with the prescribed `LD_LIBRARY_PATH` and `_rocm_sdk_devel/bin/hipcc`. Session 3 (primary,
fresh row seeds) loads: 2.23 before and after — nothing PROVISIONAL (threshold 4).

## STEP 0 — PLE is on the pure-decode path (finding, before anything else)

**PLE is (a) on the decode path: always-on main-model bookkeeping, not drafting-only.**
Disabling MTP / lookups / DFlash2 does not disable it. Only two things turn it off:
`--no-ple`, or a pack/model without the PLE weights/table (`PleRun::ready()` false).

Evidence, in the order the code fires:

1. **The table is auto-discovered by default.** Unless `--no-ple` is given,
   `generate.cpp:4210-4213` finds the shard holding `per_layer_token_embd.weight` and sets
   `o.ple_gguf`; `:5078` opens it (`PleTable`, `--ple-io direct` in production).
   `PleRun::ready()` (`include/strata/core/layer.hpp:579-587`) needs only
   table-open + hist/emb buffers + PLE block weights present — no drafting condition anywhere.
2. **The main model consumes it.** `block_layer_pre` (`src/core/layer.cpp:1499-1534`) runs
   `ple_block(ple->emb_dev, bb.R, …)` into the residual stream at layer 1 whenever
   `ple->ready()`. The verifier's captured graph does the same (`src/core/verify.cpp:1489-1585`,
   `ple_on = ss.ple.ready() && ple_stage()`, `verify.hpp:593`: this stage holds layer 1).
3. **The gather fires at T=1 with drafting disabled.** `Verifier::run()` computes
   `do_ple = ss.ple.ready() && ple_stage()` (`verify.cpp:3288`) with no reference to
   `draft_on`/speculation, then gathers at `:3308` (early-flag mode), `:3421` (ar-on path) or
   `:3523` (k==0, after layer 0's ring, before layer 1 is released). Batch path `:4625`,
   pipelined path `:5277` — same gate. The CLI loop likewise calls
   `ple_issue_token`/`ple_finish_token` once per token (`generate.cpp:19449,19464`), inside
   the token timer, no drafting gate.
4. **The three call sites named in the task split as follows:** `mtp.cpp:1769` and
   `generate.cpp:18164,20117` are *prefetch only* (`prefetch_rows` into the row cache during
   drafting/DFlash2) — they warm the cache earlier but are not the gather. The verify.cpp
   sites (`3293,4623,5194` + their `gather_batch` collects) are the actual per-window gather
   and fire on plain T=1 decode.

So for the operator's target configuration (pure decode, all drafting off), PLE costs, when
enabled (the default): an intrinsic **154 µs per token at T=1** (measured below, 16 rows
issued concurrently, cache off), of which the engine hides whatever overlaps the
issue→collect window (see H2). It is not an idle path, and it is worth optimising — but the
exposed cost is smaller than the intrinsic cost because the engine already issues early
(`prefetch_rows` at stage start, `verify.cpp:3296`; collect after layer 0, `:3523`).

One correction to the task's framing: "~5.4 µs SSD random-read latency per job" does not
survive measurement. 86.1/16 = 5.4 µs is throughput arithmetic, not latency. The reader's
own counters (`ple_io_report`, session 3) show per-read completion p50 = **1,335 µs** at the
harness's 256-deep batch queue with a 16-thread pool (that number is mostly queueing behind
16 pool threads, Little's law), and a single token's 16 parallel reads take **154 µs**
end-to-end (below). Everything here is latency/queueing, not bandwidth — which is why the
honest metric in this report is µs/token, not % of 643.3 GB/s (see "Metric").

## Metric (and why % of peak is meaningless here)

Reported, per the fmt-bench harness definition kept exact for comparability
(`fmt_bench.cu:718-812`: `PleIo::Direct`, cache off, max_inflight 256, 256 fresh random
tokens in ONE `gather_batch`, µs/token = total/256):

- **Batch µs/token** (fmt-bench metric; a *throughput* number at 256-token batches), and
- **T=1 intrinsic µs** (16 rows, one token, issue→collect→dequant; newly measured here
  because the batch number is not T=1 latency), and
- **Syscall bytes/token** (what the reader actually asks the device for),
- useful bytes/token = 5,120 (16 × 320 B), page bytes/token by the `ple_reader.cpp:454-456`
  formula with the true table base (base = 288; see below).

Useful throughput at baseline is 5,120 B / 87.13 µs = **0.059 GB/s = 0.009% of 643.3 GB/s**.
That percentage says nothing: the path moves 5,120 useful bytes per token and is bounded by
random-read *latency and queue depth*, so any % of streaming peak is a category error. The
adoptable gate used here instead: ≥5% faster at bit-identical output (memcmp-proven), plus
the bytes/token reduction. (The task schema's 80%-of-peak gate presupposes a bandwidth-bound
kernel; this is not one.)

Table geometry proof: `per_layer_token_embd.weight` data starts at file offset **288**
(base%512 = 288, base%4096 = 288), 320,001,536 rows × 320 B. With that base, a 4 KiB-page
read per row costs a median **70,480 page bytes/token = 13.77× amplification** (fmt-bench's
base-relative estimate was 69,824 = 13.64×; the difference is the base-288 straddle class).

Dequantisation is not the problem: `bf16_dequant_row` over a full 256-token batch costs
**0.24 µs/token** (measured, no IO) — 0.3% of the batch time.

## Harness / arms

`opt3-bench/opt3_bench.cu` (built by `opt3-bench/build.sh` with the build's own flags,
`--offload-arch=gfx1201`, linked against copies of live `libstrata_kernels.a` +
`libstrata_core.a`). Arms, all timed over identical boundaries (submit → collect → dequant),
counterbalanced order rotated per rep (ABBA-style rotation, `order_pos` recorded):

| Arm | What |
|---|---|
| `A16_direct4k_pool16` | **Baseline = production**: `PleTable::gather_batch`, `PleIo::Direct`, cache off, inflight 256, `STRATA_IO_THREADS=16` (production default) |
| `A64_direct4k_pool64` | Baseline with `STRATA_IO_THREADS=64` (env only, no code change) |
| `B_buffered320_pool16` | Independent pool reader (`opt3_bench.cu:38`), buffered `pread` of exactly 320 B/row, 16 threads |
| `C_direct512_pool16` | Same pool, `O_DIRECT`, 512 B-sector-aligned reads (`opt3_bench.cu` Pool mode 1), 16 threads |
| `C_direct512_pool64` | Sector reads, 64 threads |
| `gpu_device_resident` | New HIP kernel `ple_rows160_kernel` (`opt3_bench.cu:69`, warp-per-row BF16→F32), table subset (1M rows, 320 MiB) in VRAM |
| `gpu_pinned_host` | Same kernel over a `cudaHostAlloc` table subset (zero-copy over PCIe) |

≥5 reps everywhere (7), medians + every raw rep kept (`opt3-bench/results-raw.jsonl`,
session 3 primary; sessions 1–2 kept as `results-raw-session1.jsonl`,
`results-raw-session2-warmB.jsonl` — see the buffered-cache note under H1).
Positive control: 2 GiB streaming read **625.5 / 625.9 / 625.6 GB/s** (≥600 ✓, session valid).
Correctness before timing, per arm: gathered raw bytes `memcmp` vs a direct file `pread`,
and dequantised floats `memcmp` vs `bf16_dequant_row(file bytes)` — exact, all arms PASS
(`type:"check"` lines in the raw file). The 512 B alignment was probed first on the real
shard (`probe512.out`): length-512 and offset-512 `O_DIRECT` preads succeed and match
buffered bytes exactly; unaligned/320 B `O_DIRECT` correctly returns EINVAL.

## Results (session 3, cold; T=1, bytes/token = per token)

Batch = fmt-bench metric (256 tokens per call). T=1 = median of per-rep medians over
64 trials/rep (448 trials/arm; raw trials in `results-raw.jsonl`).

### Batch throughput (fmt-bench metric)

| Arm | median µs/token | all 7 reps | syscall B/token | useful GB/s |
|---|---:|---|---:|---:|
| A16 baseline | **87.13** | 90.33, 87.21, 86.51, 87.13, 88.25, 86.72, 86.30 | 70,480 (page) | 0.059 |
| A64 (threads 64) | **42.10** | 43.20, 42.21, 41.82, 42.10, 41.54, 41.70, 42.39 | 70,480 | 0.122 |
| B buffered 320 B | **83.51** | 85.20, 83.62, 84.08, 83.09, 83.51, 83.22, 82.54 | 5,120 | 0.061 |
| C sector-512, 16 thr | **73.96** | 74.75, 73.59, 73.68, 74.45, 74.00, 73.96, 73.13 | 13,314 | 0.070 |
| C sector-512, 64 thr | **26.43** | 26.43, 26.44, 26.42, 26.01, 27.12, 26.57, 26.00 | 13,314 | 0.196 |

Baseline reproduces the fmt-bench number (87.13 vs 86.1 µs/token, +1.2%) — the metric
definition is unchanged and comparable. `ple_io_report` (A16): 35,855 SSD reads, 158.3 MB,
read p50 1,335 µs / p99 1,513 µs (queueing at depth 256 over 16 pool threads), blocked
240.0 ms. (A64: same reads, p50 569 µs.)

### T=1 intrinsic latency (16 rows, one token)

| Arm | median µs/token | per-rep medians (7) |
|---|---:|---|
| A16 baseline | **154.2** | 170.8, 152.4, 162.0, 158.5, 154.2, 151.2, 150.4 |
| A64 | **158.0** | 196.2, 163.1, 156.6, 155.7, 158.0, 150.0, 161.7 |
| B buffered | **151.6** | 163.9, 153.4, 152.9, 150.9, 147.5, 151.6, 147.2 |
| C sector-512, 16 thr | **134.3** | 135.7, 133.1, 132.1, 134.3, 134.3, 134.5, 132.8 |
| C sector-512, 64 thr | **136.5** | 137.8, 135.6, 135.2, 137.1, 136.5, 137.1, 135.0 |

### GPU prototype (H3)

- Symbol present: `nm -C opt3_bench` → `ple_rows160_kernel(unsigned short const*, unsigned int const*, float*, int)`
  (device symbol + `__device_stub__`, `opt3-bench/symbols-evidence.txt`). The existing
  `iq_embed_rows` refuses this shape outright (`src/kernels/cuda/iq_kernels.cu:5464`:
  `n_embd % 256 != 0` → exit), confirming no production GPU path exists for 160-wide rows.
- Launch proven: events around 200 back-to-back launches, `cudaDeviceSynchronize` err = 0,
  output `memcmp`-exact vs CPU `bf16_dequant_row` on the same bytes (finite-pattern table,
  mean_sq 0.322, non-degenerate).
- Device-resident T=1: **2.944 µs/launch** (16 rows; reps 3.075, 2.941, 2.943, 2.946, 2.944,
  2.945, 2.944) — queued-launch throughput, launch overhead amortised; batch-256:
  0.0173 µs/token (296 GB/s useful — a cache-resident ceiling figure, not a deployable one).
- Pinned-host (zero-copy) T=1: **5.666 µs/launch** (reps 5.813, 5.650, 5.671, 5.676, 5.666,
  5.661, 5.659) — i.e. *if* the table were RAM-resident, the gather would cost ~5.7 µs
  queued instead of 154 µs. It is not RAM-resident (see H3 verdict).
- mmap probe (`mmap_probe2.cu`): `cudaHostRegister` over a 2 GiB mmap window succeeds and
  the kernel reads it correctly, but RSS jumps 41 MB → 2,139 MB at registration — registration
  **pins eagerly**. A 95.37 GiB table cannot be registered on a 60 GB host.

## Verdicts per hypothesis

### H1 — read amplification: sector reads PASS (bytes), buffered FAIL (cold)

- **512 B-sector `O_DIRECT` reads work on this device** (probe above) and cut syscall bytes
  from 70,480 to **13,314/token (5.29× fewer; amplification 13.77× → 2.60×)**. At equal
  threads (16) that is worth only **1.18×** in batch time (87.13 → 73.96 µs/token) and
  **1.15×** at T=1 (154.2 → 134.3 µs): the path is latency-bound, so moving fewer bytes per
  random read helps modestly. Combined with H2's threads it is worth 3.30× (below).
  Caveat for productionising: `DirectFile` hardcodes 4096 alignment
  (`include/strata/platform/direct_file.hpp:34`, enforced `src/platform/direct_file.cpp:337`).
  512 B alignment is a property of *this* device+filesystem (NVMe LOG-SEC 512); a production
  change must probe alignment at open (try 512, fall back to 4096) rather than assume it,
  and the Windows overlapped path needs the same treatment. Not done here (bench-only proof).
- **Buffered exact-320 B pread: FAIL cold** (83.51 vs 87.13 µs/token batch; 151.6 vs 154.2 µs
  T=1 — noise-level). Syscall bytes drop to 5,120/token, but each random row still faults a
  4 KiB page from the SSD through the page cache; neighbours are hash-random over 320M rows,
  so page-cache reuse is negligible and the device still transfers pages. (Warm-cache trap,
  measured and discarded: session 2 re-ran the same deterministic row seeds after session 1
  had touched those pages; buffered suddenly showed 3.72 µs/token and 11.5 µs T=1. That is
  page-cache hits, not a cold path — session 3 uses fresh seeds and is the cold number.
  Anyone re-measuring buffered PLE must use fresh rows or drop caches.)
- Page-deduped batching already exists (`ple_reader.cpp:439-471`, by-page map + offset sort)
  and is not the lever at T=1: 16 hashed rows land on ~16 distinct pages (dedup counters in
  `ple_io_report` confirm ~0 dedup). `MADV_RANDOM`/readahead advice is inapplicable to the
  direct path and, per the buffered arm, would not change cold random-read latency.

### H2 — concurrency: PASS for batch/prefill, correctly inert at T=1

- The batch bottleneck is the **16-thread `DirectFile` pool** (`src/platform/direct_file.cpp:319`,
  `io_threads(16)`, clamped ≤64 at `:63-67`), not the reader's 256 inflight slots: raising
  pool threads 16 → 64 (env `STRATA_IO_THREADS=64`, zero code change) gives **87.13 → 42.10
  µs/token (2.07×)** on the production reader, and 73.96 → 26.43 (2.80×) on sector reads.
  Combined best host arm (sector + 64 threads): **26.43 µs/token = 3.30× the baseline**,
  bit-identical output.
- At T=1 threads change nothing (154.2 → 158.0 µs), as they must: a token has exactly 16
  rows, so depth >16 cannot parallelise one token. The only T=1 lever left is issuing
  earlier — which the engine already does two ways: `prefetch_rows` at window staging
  (`verify.cpp:3296`, `pl_stage:5197`) and `ple_issue_token` before embedding staging in the
  CLI loop (`generate.cpp:19449`), collecting after layer 0's ring (`verify.cpp:3523`).
  The **exposed** per-token cost is therefore `max(0, intrinsic − issue-to-collect window)`
  where the window spans staging + launch + layer 0. I did not measure layer-0 duration or
  run the live engine (rules: no modification to the live binary; an exposed-cost number
  needs an engine run with its timers, e.g. `ms_ple`/`g_dt.ple_ms`), so exposed cost is
  reported as *unmeasured*, bounded above by the 154 µs intrinsic. The 2.07×/3.30× batch
  wins matter where batches exist: prefill chunks and speculative windows (T>1 gathers),
  and draft prefetch throughput.

### H3 — GPU path: kernel PASS, deployment FAIL-with-reason

The kernel works and is fast (above): warp-per-row, each lane converts 5 BF16 values,
exactly 320 B read per row, no page rounding. But there is nowhere for a 95.37 GiB table
to live on the GPU path:

- VRAM: 15.9 GiB vs 95.37 GiB table — 6× too small. Device-resident numbers are a ceiling
  prototype on a 320 MiB subset, not a deployment.
- RAM: 60 GB total on this host vs 95.37 GiB — pinned-host (5.67 µs) also impossible at
  full size, and `cudaHostRegister` on an mmap pins eagerly (RSS proof), so the
  mmap-register route needs the whole table resident too.
- A repacked smaller table (e.g. the FP8/IQ4_NL PLE packs this codebase already supports,
  51.2 GB / 26.8 GiB) would change the residency arithmetic (IQ4_NL fits RAM, still not
  VRAM) — but rule: pack changes are reported, not performed, and a quantised-table GPU
  gather is a different kernel (dequantising gather). Out of scope here.

**Ceiling statement:** if the table (or a packed form of it) ever becomes RAM-resident, a
rows160-class GPU gather over pinned host memory is worth ~5.7 µs queued per token vs
154 µs intrinsic host — the kernel prototype above is the measured ceiling argument, and
it would then need real integration (host-pinned table path + `ple_block` feeding from a
device buffer the kernel fills, instead of the current host `emb_host` → `cudaMemcpyAsync`
in `ple_finish_token`, `layer.cpp:1605-1614`).

## Proposed production changes (not applied — live tree untouched per rules)

In increasing order of value/risk; #1 is config-only and measured end-to-end on the
production reader:

1. **Raise the Linux IO pool default 16 → 64** (`src/platform/direct_file.cpp:319`,
   clamp `:63-67` already allows 64; or set `STRATA_IO_THREADS=64` in the pinned serve
   config). Measured: 2.07× on batch gather/prefill throughput, T=1 unchanged, output
   bit-identical. One-line default change; threads are blocked in `pread`, not spinning.
2. **Teach `PleReader` sector-granular jobs** (`src/ngram/ple_reader.cpp:454-471` job
   construction; `DirectFile` alignment `include/strata/platform/direct_file.hpp:34` /
   `src/platform/direct_file.cpp:337`): job = 512 B-aligned span covering the row when the
   device probe at open confirms 512 B `O_DIRECT` alignment (this host: yes; fall back to
   4096 elsewhere — Windows `FILE_FLAG_NO_BUFFERING` needs the same probe). Measured with
   #1: 3.30× batch, 1.18× at T=1, syscall bytes 70,480 → 13,314/token.
3. **GPU rows160 gather**: only adoptable alongside a residency change (packed table or a
   ≥96 GB-RAM host). Kernel prototype: `opt3-bench/opt3_bench.cu:69`; production home would
   be a specialised kernel beside `iq_embed_rows` (`src/kernels/cuda/iq_kernels.cu:5464`
   refuses width 160 today) or a generalisation of it. Do not ship against the BF16 table
   on this hardware class.

## Files

- This report: `/var/home/aaltamirano/strata-plans/opt-3-ple.md`
- Bench: `strata-plans/opt3-bench/{opt3_bench.cu,build.sh,run_full.sh,mmap_probe.cu,mmap_probe2.cu}`
- Raw reps (all trials, sessions 1–3): `opt3-bench/results-raw.jsonl` (session 3, primary),
  `results-raw-session1.jsonl`, `results-raw-session2-warmB.jsonl` (buffered warm-cache
  artefact, kept to show why fresh seeds matter), `smoke.jsonl`
- Symbol + probe evidence: `opt3-bench/symbols-evidence.txt`, `opt3-bench/probe512.out`
- Logs: `opt3-bench/run-session{1,2}.log`, `run-full.log`
