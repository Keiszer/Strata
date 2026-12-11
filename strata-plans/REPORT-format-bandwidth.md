# Per-format memory throughput of the pruned MXFP4 model's kernel paths

Measured on RX 9070 / gfx1201, decode T=1, pinned pruned-MXFP4 model shapes.
**Denominator: 643.3 GB/s** — measured read-only streaming peak
(`strata-plans/bw-peak/peak_bw.cpp`, 2 GiB buffer, best of 3×20; copy R+W = 584.4 GB/s).
Spec sheet for this card is 640 GB/s, so the measurement agrees within 0.5%.
The `memoryClockRate × 2 × bus/8` formula prints 80.5 GB/s here and is wrong by 8× on GDDR6.

Session controls: every session re-measured a plain 2 GiB streaming read (≥600 GB/s required;
sessions reported 625.6–640.3). Loads ≤3.30 in all reported runs, so **no row is PROVISIONAL**.

## The four formats — there are no others

The model contains BF16, MXFP4 (type 39), Q8_0 and F32 and nothing else (1224 tensors,
130.22 GiB; no F16, no other quant type). BF16 is 73% of model *bytes* but almost none of decode
*traffic*: 95.37 GiB of it is the `per_layer_token_embd` lookup table, whose rows are 320
contiguous bytes.

## Results

| Format / kernel path | Before | After | % of 643.3 | Verdict |
|---|---:|---:|---:|---|
| **MXFP4-39** full grouped, ne=320 (chunk) | 353.1 | **612.4** | **95.2%** | PASS at this shape |
| └ gate/up only | 402.7 | 567.6 | 88.2% | |
| └ down only | 275.5 | 573.0 | 89.1% | |
| **MXFP4-39** full call, **ne=8 (production)** | 332.0 | **408.5** | **63.5%** | +23.1%, **below the 80% bar** |
| **Q8_0** attn_q 2560×12288 | 613.5 | — | **95.4%** | above bar, untouched |
| **Q8_0** head 2560×248320 | 669.3 | — | **≈100%** | above bar, untouched |
| **BF16** indexer 2560×512 | 349.4 | **425.9** | **66.2%** | +18.2% vs env-clean, **+2.2% production-effective** |
| **BF16** router 2560×256 (pinned form) | 239.8 | **308.9** | **48.0%** | +25.2% vs env-clean, **+3.2% production-effective** |
| **F32** router 2560×256 (q36 form) | 355.2 | **426.6** | **66.3%** | **+18.0% production-effective** |
| **BF16 PLE** gather (host, no GPU kernel) | 154.2 µs/tok | 134.3 µs/tok | n/a | 3.30× batch, 1.15× at T=1 |

Every number above comes from a kernel whose symbol was found in the shipped artifact and whose
launch was proven, with output checked against an independent CPU oracle. `mxfp4_folded.cu.o` is
still 1,536 B with zero kernels, and **no number here touches it**.

## MXFP4-39: 54.9% → 95.2% (chunk) / 51.6% → 63.5% (production)

**Inefficiencies found.** (1) `Split<39>::load` (`iq_kernels.cu:1266`) assembled every 32-weight
block through `get_int_b1` — four byte loads + shifts — at a 17-byte block stride. (2) The dot was
dominated by *lookup*, not arithmetic: `get_int_from_table_16` (:67-92) costs 6 `v_perm` per 8
nibbles, ×2 per block = **12 v_perm per 32 weights against only 4 dp4a**. (3) The down kernel's
rows are 40 dots = **2 lane iterations**, so per-row fixed cost (shuffle reduction :1562-1563, tail
scale) is amortised over nothing — which is why down (42.8%) trailed gate/up (62.6%) on the same
format. (4) Every one of 320 grid-row blocks re-staged the same 720 B `hq` into LDS behind two
barriers (:2441-2448). (5) Type 39 is excluded from EXPDEC (:4160-4167), so it can never take the
good path.

**Change attempted, on the ROCm side.** H2 replaced the table lookup with a **1-`v_perm` + SWAR-sign**
formulation (`mxfp4_cvt_word`): magnitudes come from one perm, the sign is applied as
`t=(mag|0x80808080)-(signmask&(mag<<1))`, then `t^0x80808080`. Exact because `mag≤12` so
`mag<<1≤24` never carries across a byte and the biased value stays ≥116 so the subtract never
borrows. **Native FP4 conversion instructions are absent on gfx1201 — verified by compile probe;
they are gfx950-only** — so this was the ceiling-preserving path, not a workaround. H3 routed type
39 through the pre-existing `sub8` down helper (shared with types 20/40), fixing (3) and (4).
H1 (vectorised block loads) **failed honestly: −0.4%, SASS-identical** — the compiler already
merged the byte loads into B64.

**Result.** +73.7% at the chunk shape, **+23.1% at the production ne=8 shape**, and **bit-exact**:
end-to-end byte-identical across 346 shape entries (5,563,902 B, sha256 `8a6340de1264…`), with the
lookup substitution verified exhaustively against `kvalues_mxfp4` for all 16 codes in all nibble slots.

## BF16 + F32 small GEMV: the headline overstated the deployable win

**Inefficiencies found.** The kernel's fast path was **dead code on this arch**: the constant-trip
loop issuing all five load pairs up front (`native_bf16.cu:72-83`) is gated on `mmvf_fast()`, and
`mmvf_fast_bit()` returns 0 under `__HIPCC__` (:345-346). HIP always ran the general loop with
~1–2 outstanding loads per thread. Plus a 3-stage reduction per row for 5,120 B of work, and
parallelism that scaled with `n_out` (512 blocks → 54.3%, 256 blocks → 37.3% at identical
per-thread work). For F32, `k_gemv_f32` launched a **32×1 grid = 8,192 threads** for 2.62 MB with
20 dependent `float4` iterations into one accumulator (`q36_engine.cu:217-219`).

**Change attempted.** Enabled the unrolled path on gfx1201 (the gate was an SM120-only measurement
policy, not an architectural limit), added multi-accumulator preload, and non-temporal loads on
weights. Warp-per-row tied, rows-per-block lost, BF16 split-K lost (extra graph node), NT
activations and LDS staging lost.

**Result, stated at the right baseline.** Against an *env-clean* build: indexer +18.2%, router
+25.2%, F32 +18.0%. But **production already sets `STRATA_SMALL_UNR=3` (`arch_defaults.cpp:58`)**,
so production already runs the unrolled path: the deployable BF16 delta is **+2.2% / +3.2%** —
below the schema's 5% gate. Only **F32's +18.0%** is a genuine production-effective win (that
kernel has no env/default gate), at a cost of ≤2 ULP from reassociation (`max_abs 9.5e-7`);
BF16 stays bitwise.

## Why 80% was not reached, with arithmetic

**Small GEMV: CLOSED AS UNWORTHY.** Fixed per-graph-node cost is **2.15–2.35 µs**, confirmed two
independent ways (empty-kernel probe; fitted scaling series 64–4096 rows giving a 2.33 µs
intercept). Against floors of 2.04 µs (router) and 4.08 µs (2.62 MB shapes), that fixes the
ceilings at **313 GB/s (48.7%)** and **421 GB/s (65.5%)** — the finals sit at 99.8–100.1% of those
ceilings, i.e. at the streaming floor once node cost is removed. Reaching 80% would need fixed
overhead ≤0.51 µs (router) / ≤1.02 µs, a factor 2–4 below measurement. **No kernel-internal change
can get there; the remaining lever is node fusion, which is a different change.**

**MXFP4-39 at production shape: 63.5%, fixed-cost bound.** ne=8 needs ≤40.59 µs against a
32.47 µs floor — only 8.12 µs of headroom while gate/up alone costs 9.79 µs and swiglu fusion is
worth ~2.6 µs.

## PLE: closed, and the framing corrected

The 86.1 µs/token I first reported was a **256-token batch throughput** figure; true T=1 intrinsic
latency is **154.2 µs/token**. Amplification was 12.8× (320 B row fetched as a 4 KiB page).
**512 B-sector `O_DIRECT` works on this NVMe** (70,640 → 13,320 syscall B/token) and **pool 16→64**
gives 2.07× batch → 26.43 µs/token combined, bit-identical. But at T=1 only 16 jobs exist, so the
T=1 gain is **1.15×** (154.2 → 134.3 µs) — and in the engine that latency is **largely hidden**
(prefetch `verify.cpp:3296`, collect `3421/3523`, behind ~220–350 µs of layer-0 work), so the
honest user-facing statement is: **PLE costs ≈nothing per decode token; the win is batch/prefill
throughput.** The GPU path was built, symbol-proven and memcmp-exact at 2.944 µs/launch, then
correctly rejected: **95.37 GiB fits neither 15.9 GiB VRAM nor ~60 GB RAM.**

## Adoption recommendation

| Change | Recommendation |
|---|---|
| MXFP4-39 H2 SWAR lookup + H3 sub8 down | **Adopt, conditionally** — land in live `iq_kernels.cu` + rebuild touched backends, landed-build engine parity on the real pack, a same-session **ne=8 ABO of the exact combo** (GU-sub16 alone was −4.16% at ne=8), land the exhaustive cvt test, and record 63.5% (production) separately from 95.2% (chunk) |
| F32 router preload + NT (`q36`/split path) | **Adopt** — +18.0% production-effective; ideally test the grouped-expression form first for a bitwise variant |
| BF16 patch as a package | **Do not adopt** — the flip is redundant in production, the new HIP branch **overrides the `026` / `STRATA_GFX12_DEFAULTS=0` opt-outs** (`native_bf16.cu:362-378`) and was not measured on gfx1200/1250; the only deployable part is NT-weights at +2.2/+3.2%, below the 5% gate |
| PLE pool 16→64 | **Adopt** (batch/prefill throughput) |
| PLE 512 B sector | **Defer** — syscall bytes were derived, not measured; `Pool` silently discards short reads; the last table row's 1024 B span ends 224 B past EOF |
| PLE GPU gather | **Rejected** — residency arithmetic |

## Branches (each change isolated, pushed to `agentfork` = Keiszer/strata-mxfp4-rdna)

| Branch | Contents |
|---|---|
| `opt-1-mxfp4-swar-sub8` | `src/kernels/cuda/iq_kernels.cu` change + report + review + H1/H2/H3/H23 variants |
| `opt-2-gemv-mmvf-unroll` | `native_bf16.cu` + `q36_engine.cu` + report (**carries the 026 opt-out defect above**) |
| `opt-3-ple-sector-pool` | bench-only prototypes + report + review; **no `src/` change** |
| `bench/fmt-bench-harness` | the harness that produced this table |

Push to `origin` (dardeaw) was **denied 403** — the authenticated identity is Keiszer.

## Unverified / open

- The MXFP4 full-call number (95.2%) exceeds what its parts imply (88.5%) by an unexplained 103 µs;
  the baseline shows the same direction, so it is not new, but it is unexplained.
- No interleaved production-config ABBA for the BF16 2–3% (cross-run/screen inference).
- The F32 bitwise variant (grouped expression) was not tested.
- PLE: in-engine exposed cost and cache hit rate not measured; the mmap RSS proof was not saved.
