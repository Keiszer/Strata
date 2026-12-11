# rev-3 — review of opt-3 (BF16 PLE row gather)

Read-only review of `/var/home/aaltamirano/strata-plans/opt-3-ple.md` against
`opt3-bench/results-raw.jsonl` (+ sessions 1–2, `probe512.out`, `symbols-evidence.txt`,
`opt3_bench.cu`), `fmt-bench.md`, and the live engine call sites. No source edited, nothing re-run.

## Recomputed numbers (my medians from the raw reps, not the report's table)

Batch = fmt-bench metric (256 tokens/one `gather_batch`, µs/token = total/256). T=1 = median of
7 per-rep medians × 64 trials (448/arm). Control (session 3): 625.538 / 625.864 / 625.570 GB/s,
median **625.57 ≥ 600 ✓** (sessions 1–2 medians 626.1 / 625.9 also valid).

| Arm | Batch µs/tok (recomputed) | Report | T=1 µs (recomputed) | Report |
|---|---:|---:|---:|---:|
| A16 baseline (prod, 4 KiB, pool16) | **87.13** | 87.13 ✓ | **154.2** | 154.2 ✓ |
| A64 (pool64) | **42.10** | 42.10 ✓ | **158.0** | 158.0 ✓ |
| B buffered 320 B pool16 | **83.51** | 83.51 ✓ | **151.6** | 151.6 ✓ |
| C sector-512 pool16 | **73.96** | 73.96 ✓ | **134.3** | 134.3 ✓ |
| C sector-512 pool64 | **26.43** | 26.43 ✓ | **136.5** | 136.5 ✓ |
| GPU device-resident (queued) | — | 2.944 µs/launch | median **2.944** ✓ | 2.944 |
| GPU pinned-host (queued) | — | 5.666 µs/launch | median **5.666** ✓ | 5.666 |

Ratios recomputed: pool64-on-4K **2.07×** batch (87.13/42.10), sector-at-16thr **1.18×** batch,
**1.15×** T=1 (154.2/134.3), combined **3.30× batch** (87.13/26.43), threads inert at T=1
(154.2→158.0). Every headline time median reproduces exactly. Byte figures do not (see §2):
raw per-rep medians are page **70,640** B/token and sector **13,320** B/token, not the table's
70,480 / 13,314 (the former is rep 0; the latter is ≈ the analytic mean 13,312). Effect on
ratios <0.3% (amplification 13.80× → 2.60× either way).

## 1. Validity — PASS-WITH-CAVEATS

- Medians, ratios, control (above) all recompute from `results-raw.jsonl`. Baseline reproduces
  fmt-bench's 86.1 µs/token within 1.2% (87.13), confirming the same metric: fmt-bench row 5 was
  a 256-token batch throughput figure, not T=1 latency — worker claim (f) is correct.
- Counterbalance is genuinely present in execution order (`opt3_bench.cu:205`
  `std::rotate(order, rep%5)`; raw file sequence rotates A16→A64→B→C16→C64…), **but** the JSON
  `order_pos` field is the constant arm index (`opt3_bench.cu:218-219`), so rotation is only
  visible by reconstructing file order. Mislabelled, not absent.
- Loads: every one of 2,312 samples in session 3 is exactly 2.23 (`load1m()` is really called
  per rep/trial, `opt3_bench.cu:213,226`; the host phase is only seconds long, so a constant
  1-min loadavg is plausible). ≤4 ✓, but treat as recorded, not measured-per-rep evidence.
- Metric discipline: **the report never presents 3.30× as a decode win** — H2 and proposal #2
  consistently pair "3.30× batch" with "1.18×/1.15× at T=1, threads inert at T=1". No FAIL here.
- Stub check (schema): PASS. I ran `nm -C` myself: `ple_rows160_kernel` (D) +
  `__device_stub__` (T) in `opt3_bench`; `gpu_check` lines show err=0 with exact memcmp.
- Minor: T=1 row sets differ per arm (seed includes arm index, `opt3_bench.cu:222`), unlike batch
  rows (shared per rep, `:207`).second-order noise over 448 trials.

## 2. Amplification honesty — FAIL (as stated)

- The byte counts are **derived, not measured** — no strace or equivalent anywhere. Page/sector
  bytes come from closed-form geometry (`opt3_bench.cu:110-115,208-209,216`); for the production
  arms `sysb = pb` by construction (`:158,216`), for C arms `sb` is the sum of requested job
  lengths (`:59,165`). The values are arithmetically right — analytic means over the offset
  period are 4,416 B/row (page) and 832 B/row (sector), and A16's own `ple_io_report`
  (158.3 MB / 35,855 reads = 4,416 B/read) corroborates the baseline — but "syscall bytes" in
  the report means *requested* bytes, and should be labelled as such.
- **Silent short-read path exists in the bench pool**: `opt3_bench.cu:51-53` —
  `if (got==len) memcpy(...); (void)got;` then `done++` regardless. A short read leaves stale
  destination bytes and timing continues. No fallback; the fast arm would silently corrupt.
- **End-of-table row is provably broken for sector reads.** The shard file size is exactly
  102,400,491,808 B = table end (base 288 + 320,001,536×320). The last row's 512 B span is
  1,024 B ending **224 B past EOF** → `pread` returns 800 B → bench pool silently keeps stale
  bytes. Probability per draw is ~3×10⁻⁹, but the row is hash-reachable and productionising
  §proposal-2 without a last-row clamp/fallback (production `PleReader::finish`,
  `src/ngram/ple_reader.cpp:228-237`, would hard-fail instead) ships a correctness bug.
- Straddle/end coverage is not systematic: check = 16 random rows once per arm
  (`opt3_bench.cu:176-186`, ~1.25 page-straddles expected but none enumerated);
  `probe512.out` is 3 mid-file offsets (~16 MiB) only. Sector-span arithmetic itself is
  geometry-independent, so straddle rows are very likely fine — but "every row" is unproven,
  and the one row class I could prove (last row) fails.

## 3. Attribution — PASS-WITH-CAVEATS

- Separable arms exist: A64-vs-A16 is threads-only on the *production* reader (env read at
  open, `src/platform/direct_file.cpp:63-67`, clamp 64; Linux pool default 16 at `:319` ✓);
  C64-vs-C16 is threads-only in the bench pool; B-vs-C16 is buffered-vs-sector in the same pool.
  Combined C64 exists, and the interaction is honestly visible (threads worth 2.07× on 4 KiB
  but 2.80× on sector — not multiplicative, and the report does not claim it is).
- Caveat: **C16-vs-A16 (the 1.18× / 1.15× sector effect) also swaps the reader implementation**
  — production `PleReader`+`DirectFile` (page dedupe, offset sort, slab) vs the bench `Pool`
  (`opt3_bench.cu:38-66`). Dedup is ~0 here (35,855 reads / 35,856 rows) so the confound is
  likely small, but strictly it is two variables.
- Thread increase does not merely move work: Linux pool threads block in `pread`
  (`direct_file.cpp` POSIX worker), dequant is serial host work in both arms (0.24 µs/token,
  measured), and at T=1 it correctly does nothing (16 jobs).

## 4. Exposure — PASS-WITH-CAVEATS (worker honest; the code settles it further than the report does)

The 154 µs is **intrinsic, and in the Verifier path it is largely hidden**, not exposed:

- `Verifier::run` issues async reads at window staging — `prefetch_rows` (`src/core/verify.cpp:3296`)
  → `PleTable::prefetch_rows` (`src/kernels/ngram.cpp:502-512`) → `PleReader::issue` on the IO
  worker thread — and collects later. In the all-resident path the graph is launched first and
  `gather_batch` blocks the host at `verify.cpp:3421` while the GPU runs layer 0; the graph spins
  at layer 1's `wait_flag_ge(m_flag_,1)` (`verify.cpp:1489-1492`, gated `ple_on =
  ss.ple.ready() && ple_stage()`, `:1350`) until the host raises the flag. In the doorbell path,
  collect is at `k==0` after layer 0 rang and its CPU experts were served (`verify.cpp:3518-3524`;
  the in-code comment states the overlap explicitly).
- Window available = staging remainder + launch + layer-0 GPU time. At a realistic pure-decode
  rate of ~60 tok/s (16.7 ms/token; comparable figures 59–96 tok/s in `docs/DETAILS.md` /
  coordinator log), layer 0 ≈ token/48 ≈ **220–350 µs > 154 µs intrinsic → exposed ≈ 0** in
  steady state. Even fully exposed, 154 µs is only ~1.0–1.5% of one token.
- The exceptions prove the rule: `early_ple_flag_mode` defaults to 2 on HIP
  (`verify.cpp:377-387`), so the *first* launch of each graph gathers before launch
  (`verify.cpp:3305-3313`) with the prefetch only µs old → ~full 154 µs exposed once per graph,
  amortised to ~0 (the code comment at `:371-376` prices always-early at ~1.4% of decode —
  consistent with 154 µs / ~11 ms). The legacy CLI path (`src/program/generate.cpp:19449-19464`)
  issues→finishes around `put_input` only, so there it *is* exposed; but native-pack pure decode
  goes through the Verifier (`generate.cpp:19437`).
- Bench arms run with the row cache **off** (`opt3_bench.cu:127`); production defaults to a
  1M-row cache (`include/strata/kernels/ngram.hpp:154`, consulted in `ple_reader.cpp:449-454`),
  so 154 µs is a cold-cache upper bound even before overlap.

Worker's "exposed cost unmeasured, bounded above by 154 µs" is accurate but understates what the
call sites already prove. **Real win location: batch/prefill/speculative-window gather throughput
(where collect queues are deep and on the critical path), not steady-state T=1 decode.**

## 5. Correctness — PASS-WITH-CAVEATS

- What was compared is the right thing: A arms — dequantised floats `memcmp` vs buffered file
  `pread` + `bf16_dequant_row` (exact); B/C arms — raw bytes `memcmp` per row **and** dequantised
  floats `memcmp` (`opt3_bench.cu:182-185`); GPU — kernel output `memcmp` vs `bf16_dequant_row`
  on the same bytes, err=0 (`:280,321`). All `check` lines `ok=true` with identical mean_sq
  across host arms. Dequantised values match, not just raw pages.
- Scope caveat: verified **once, on 16 random rows per arm, before timing** (`:176-186`). Timing
  batches/T=1 trials are never re-checked, so with the §2 silent-short-read pool the timed C-arm
  outputs are unverified after the check. "Bit-identical" is proven for gather output on check
  rows; no engine-level output comparison was run (worker states bench-only — accepted).

## 6. Ceiling (H3) — PASS

Workers arithmetic checks out on this host (verified directly): table =
320,001,536 × 320 B = 102,400,491,520 B = **95.37 GiB**; VRAM total =
17,095,983,104 B = **15.92 GiB** (6.0× short, before the resident model); RAM MemTotal =
63,152,576 kB ≈ **60.2 GiB** (table is 1.58× all of RAM, ~2.1× available). Pinned-host and
mmap-register routes both need the whole table resident; the eager-pin claim itself rests on
`mmap_probe2.cu:19-23` plus an RSS figure (41 MB → 2,139 MB) for which **no output log was saved**
in `opt3-bench/` — unverified from evidence, mechanistically plausible for HIP `cudaHostRegister`,
and moot given the RAM bound.

Could any GPU variant work at T=1? No, by arithmetic, not preference:
- **VRAM window:** 15.9 GiB holds 53.5M rows = 16.7% of the table. Hash rows are uniform-random
  in the bench (real trigram locality is unmeasured and already served by the 1M-row host cache),
  so ~83% of tokens still pay SSD latency on the miss path — the latency §4 shows is mostly
  hidden anyway.
- **Host-pinned staging + GPU kernel:** the host must still perform the same SSD reads
  (~134–154 µs) to fill staging; the kernel then adds launch latency on top of a 5.7 µs *queued*
  figure (200 back-to-back launches of the same rows, `opt3_bench.cu:289-294` — sync-per-token
  would be higher), replacing a ~0.02 µs/token host dequant. Strictly worse.
- **GPU-issued SSD reads / prefetch-next-token:** no GDS/NVMe path exists in tree, and the next
  token's hash rows are unknowable until sampling. Speculative drafts already prefetch into the
  host cache (`mtp.cpp` sites cited in STEP 0).
- The floor is physical: 16 parallel cold random reads cost ~134 µs (sector) regardless of who
  issues them. The GPU kernel only helps *after* residency, which this hardware cannot offer for
  the BF16 table. (A packed IQ4_NL table, 26.8 GiB, would fit RAM — a different pack and kernel,
  correctly reported-not-performed by the worker.)

STEP 0 (claim a) verified: `PleRun::ready()` (`include/strata/core/layer.hpp:579-587`) has no
drafting gate; auto-discovery unless `--no-ple` (`generate.cpp:4210-4213,3354`); consumed at
layer 1 (`layer.cpp:1499`, `verify.cpp:1489`); gathered on plain T=1 decode (`verify.cpp:3288`).

## Verdicts

| Item | Verdict |
|---|---|
| 1 Validity | PASS-WITH-CAVEATS |
| 2 Amplification honesty | **FAIL** (derived not measured; last-row sector read silently wrong in bench) |
| 3 Attribution | PASS-WITH-CAVEATS |
| 4 Exposure | PASS-WITH-CAVEATS (largely hidden at T=1 — see §4) |
| 5 Correctness | PASS-WITH-CAVEATS |
| 6 Ceiling | PASS |
| Stub/symbol (§schema-2) | PASS |

**Overall: PASS-WITH-CAVEATS.** The timing core is sound and reproducible; the byte-count
provenance and the end-of-table sector case are not, and the T=1 relevance is far smaller than
the intrinsic numbers suggest.

**Honest deployable win:** adopt proposal #1 only — raise the Linux IO pool 16→64 (config/one-line
default, already clamped at 64, threads blocked in `pread`). It is measured end-to-end on the
production reader at 2.07× for batch/prefill/speculative PLE gathers, is correctly inert at T=1,
and cannot regress output. Proposal #2 (sector reads) is worth doing eventually — 5.3× fewer
requested bytes, 1.18× batch / 1.15× T=1 intrinsic — but only after an open-time alignment probe,
a last-row clamp/fallback, and removal of the silent-short-read pattern; its expected effect on
steady-state T=1 decode rate is ≈0 because the gather is already overlapped behind layer 0
(§4). Proposal #3 (GPU rows160) should not be adopted for the BF16 table on this hardware class:
the kernel is proven, but 95.37 GiB fits neither 15.9 GiB VRAM nor ~60 GB RAM, and no windowed
variant escapes the SSD latency that dominates. PLE optimisation here is a prefill/batch-throughput
story, not a decode-rate story.

Could not verify: mmap-register RSS jump (no saved probe output); steady-state exposed cost
in-engine (needs a live-engine timer run — bounded here from call sites instead); production
row-cache hit rate under real trigram locality; engine-level bit-identical output.
