# rev-1 — MXFP4-39 decode grouped experts (opt-1: H1 / H2 / H3 / stacked)

Reviewer: rev-1 (read-only). Reviewed: `task-opt-schema.md`, `opt-1-mxfp4.md`,
`fmt-bench.md`, `folded-build-defect.md`, and the worker tree
`/var/home/aaltamirano/strata-plans/opt-1-work` (sources `src/iq_kernels_*.cu`,
`logs/diff-h{1,2,3,23}.txt`, `logs/nm-all.txt`, `results/h{1,2,3,23}-seq*/`,
`run_abba.py`, `bin/fmt_bench_*`). Harness: `wt-fmt-bench/strata-plans/fmt-bench/fmt_bench.cu`.
All medians below were **recomputed by the reviewer from the raw JSONL reps**, not copied
from the worker's tables. No source was edited; probes were compile-only (`/tmp`) and
host simulations.

## Overall verdict: PASS-WITH-CAVEATS

No number came from a stub, a bench-only path, or a vacuous oracle (checks §2–§3).
Adoption is recommended for H2 + H3-down (conditions in the final paragraph), but the
result must be recorded as **PASS at the ne=320 chunk shape (95.2%) / 63.5% at the
ne=8 production shape** — the ≥80% level gate is *not* met where production runs (§7).

---

## 1. VALIDITY — PASS-WITH-CAVEATS

Recomputed from raw reps (`results/h*-seq*/*.jsonl`, independent `statistics.median`):
every one of the 24 shape×arm medians matches `*-summary.json` exactly
(max |recomputed − summary| = 0.0000) and the worker's tables to rounding.

- **ABBA order is real**: `run_abba.py` builds B,V,V,B per round; directory sequence
  `h2/h3/h23: B V V B B V V B` (h1: `B V V B`), confirmed by file mtimes
  (e.g. h23 seq0–seq7 strictly increasing, 4 s apart). 20 reps/arm (h2/h3/h23), 10/arm (h1).
- **Controls on both arms**: baseline/variant 2 GiB streaming medians 638.0–638.3 GB/s
  in every experiment (n=12/arm, h1 n=6) — ≥600 both arms, no drift.
- **Loads honest**: recomputed max load1m h1=1.78, h2=1.94, h3=3.30, h23=2.34 — all ≤4,
  so nothing is PROVISIONAL (schema §4) and nothing was dropped.
- **Same harness/shapes/T**: one harness binary object (`bin/fmt_bench_harness.o`)
  linked against baseline/variant copies of `libstrata_kernels.a`; T=1 in every rep;
  `env -i` per invocation (`run_abba.py`); in-rep `env_STRATA_*` fields empty.
  Baselines reproduce fmt-bench (ne320 full 352.3–354.9 vs 353.1 in `fmt-bench.md`).
- **Bytes accounting correct**: ne320 full 835,584,000 = GU 557,056,000 + down
  278,528,000; ne8 full 20,889,600 likewise (harness `fmt_bench.cu:504-511`).
  Weight-bytes-only per the census rule; scratch/`hq` traffic excluded in *both* arms
  and in the parts — this is a convention, not an error introduced by the worker.

Caveats:
1. **Full > its own parts (unexplained, present in baseline too).** Stacked variant:
   GU-only 981.42 µs + down-only 486.05 µs = 1467.47 µs, but full = 1364.52 µs —
   full is 103 µs (7.0%) *faster than the sum of its parts despite also running the
   SwiGLU kernel* (`iq_kernels.cu` grouped, phase logic pristine:7149ff). Parts-implied
   full rate = 835,584,000 B / 1467.47 µs = **569.4 GB/s (88.5%)**, not 612.4 (95.2%).
   The baseline shows the same direction (1400.18+1037.30=2437.48 vs full 2369.84 µs,
   67.6 µs gap), so the A/B *delta* (+73.7%) is not created by the gap; but the
   worker's explanation ("back-to-back at high occupancy", `opt-1-mxfp4.md` ceiling
   paragraph) is an assertion, not evidence. Quote 95.2% only with the 88.5%
   parts-implied floor alongside.
2. **JSONL `kernel`/`grid` strings are hardcoded harness labels** (`fmt_bench.cu:509-511`),
   e.g. h23 reps say `native_gu_multi_kernel<39,false,false>` / `(160,NE)x256`
   while the variant actually launches `<39,false,true>` / `(80,NE)x256`. The labels prove
   nothing either way; kernel identity below rests on nm + SASS + diffs.

## 2. PARITY — PASS-WITH-CAVEATS (not vacuous)

- **Oracle is independent of the change.** The harness compares against the CPU
  `strata::dequantize_mxfp4` (`fmt_bench.cu:422,458`), which does its own scalar table
  lookup `kvalues_mxfp4[16]` (`include/strata/artifact/dequant.hpp:146,155-162`).
  The worker changed only the iq_kernels TU copy in the kernels archive; the oracle
  lives in the untouched core archive and shares no code with `mxfp4_cvt_word`.
  A vacuous-oracle failure would require the oracle to use the SWAR formulation; it does not.
- **SWAR formulation verified by reviewer simulation.** I re-simulated
  `mxfp4_cvt_word` (`iq_kernels_h2.cu:1266-1271`, used at `:1282`) on the host:
  `__builtin_amdgcn_perm` operand convention taken from the pristine GFX906 branch
  (`iq_kernels.cu:73-76`, first operand = selectors 4–7). Over all 16⁴ = 65,536
  kernel-representation words (one code 0–15 per byte lane) × 4 lanes: **bad = 0**
  against `kvalues_mxfp4`. Covers all 16 E2M1 codes × sign, `+0` (code 0), `−0`
  (code 8 → 0, matching both tables), and max magnitude ±12 (codes 7/15). The E8M0
  exponent byte is not touched by this function; its scale line in `Split<39>::load`
  is unchanged from baseline, so parity vs baseline for exponent corners follows from
  unchanged code (the harness data itself only spans exponents 118–133,
  `fmt_bench.cu:375` — a coverage limit, not a parity risk for this change).
- **Bitwise vs baseline**: H2 replaces only the integer lookup (values proven identical
  above); GU/down dot order unchanged in H2. H3 sub-warp trees reproduce
  `row_dot_multi`/`warp_sum` (`iq_kernels.cu:888-892`) order — verified by reading
  `row_dot_40_sub8` (h23:1586-1640: lane sums for t, t+16, then fadd(s8,s24), then
  xor 4,2,1 — the same tree) and `row_dot_160_sub16` (h23 diff @@ -1741: s then
  `__fadd_rn(s,s16)` replacing warp_sum's +16 step, then xor 8,4,2,1).
  Harness metrics are byte-identical strings on both arms in every invocation
  (GU 3.39632e-07, down 3.72424e-07, `ok=true`) — consistent with bitwise output.

Caveats: (a) the worker's own exhaustive-test code is **not in the tree** — only the
`bad=0` claim in the report; my host simulation substitutes for it, but the test
should be landed with the change. (b) Oracle coverage is **one expert** per invocation
(`fmt_bench.cu:388-468`, expert 0, all rows) and the down oracle consumes the kernel's
own `hq` — adequate combined with (a) and the tree argument, but multi-expert/tail
parity rests on the group-loop code reading (§4), not on a check.

## 3. STUB CHECK + PRODUCTION REACHABILITY — PASS

- **Not a stub**: reviewer ran `llvm-nm -C` on `bin/fmt_bench_baseline` and
  `bin/fmt_bench_h23`: `native_gu_multi_kernel<39,false,false>`, `<39,false,true>`,
  `native_down_multi_kernel<39,false,false>`, `<39,true,false>` all present as device
  symbols (d) with `__device_stub__` twins (normal); variant iq object is 6.77 MB
  (cf. the 1,536-byte folded stub). Launches proven per invocation by the harness
  oracle checks before timing (`fmt_bench.cu:403-468`, `hipGetLastError` clean).
- **Reached from production dispatch, no new flag**: production callers
  `src/core/peer_experts.cpp:300` and `src/core/remote_experts.cpp:342` call the same
  `native_expert_grouped` (`iq_kernels.cu:6870`) the harness times. From there:
  H2 is unconditional inside `Split<39>::load` (used by both GU and down kernels);
  `launch_gu<39>` (live :4378 condition, :4400-4401) selects `<39,false,true>` when
  sub16 is allowed — the worker's relaxed condition admits TG=39/160-dots;
  `launch_down<39>` (live :4466-4467) selects `<39,true,false>` (SUB_DOWN) by default;
  grid rows `gu_rows=16` (live :6949) and `d_rows=32` (live :7076) in grouped.
  The worker's pristine copy is md5-identical to live `iq_kernels.cu`, and
  `diff-h23` is exactly 8 hunks (H2's 2 + H3's 6) — no bench-only branch, no env gate.
  Pre-existing kill switches (`STRATA_NO_SUB16_GU`, live :3483, default off;
  `STRATA_OLD_IQ_MMVQ`) fall back to baseline paths for H3 only — safe degradation;
  neither is set by any serve config (only a CMake parity-test property).
- SASS independently re-run (`sass2.py` on live baseline object vs variant objects):
  counts reproduce `logs/sass-all.txt` exactly. H3/H23 `GU<39,false,true>` grows
  1269→3128/2557 lines and `DN<39,true,false>` 1617→3215/2438 — the sub-warp bodies
  are compiled into the launched instantiations, not folded-stubbed.

## 4. H3 CORRECTNESS — PASS-WITH-CAVEATS

- **Down sub8, every ne**: branch (`iq_kernels_h23.cu:2435ff`, live :2338) loops
  `g = blockIdx.y; g < ng; g += gridDim.y`, entry tail `n = min(GRP_NC, e1-e)` with
  n=1..4 handled, rows guarded by `valid_r` while still staging (no divergent shuffle
  exit). `hb != 20` cannot pair with the 32-row grid: `d_rows=32` is gated on
  `n_ff == 640` ⇔ `hb == 20` (live :7076). ne=1…∞ and ne=8 production are the same
  loop; ne=8 timing exercised it 20 reps/arm.
- **GU sub16 neutral — by measurement, not omission**: H3-alone GU ne320 +3.16%
  (397.96→410.54), ne8 GU **−4.16%** (417.53→400.14). The worker reports both.
  In the stack, GU 567.60 vs H2-alone 557.34 (+1.85%) is cross-session — suggestive only.
  Corollary: the exact combo the worker recommends (H2 + H3‑down *without* GU‑sub16)
  was **never measured**; the measured stack includes GU‑sub16.
- Caveat: GU‑sub16 inherits the existing sub-warp pattern of `return` on
  `row >= 2*n_ff` before full-mask `__shfl_xor_sync` (h23:2165 vs shuffle in
  `row_dot_160_sub16`). Proven shapes here (n_ff=640, 2·n_ff divisible by 16) never
  take that exit mid-warp; a future type-39 shape with n_ff not a multiple of 16
  would be formally unsafe. Gate or fix before such a shape exists.

## 5. THE ISA CLAIM — PASS (verified, both directions)

Native FP4 convert is absent on gfx1201, present on gfx950:
`amd_hip_fp4.h` guards every `__builtin_amdgcn_cvt_scalef32_pk_*_fp4*` use with
`#if __gfx950__` (SDK `include/hip/amd_detail/amd_hip_fp4.h:94,112,134,...`).
Reviewer compile probe (hipcc, compile-only): gfx1201 →
`error: '__builtin_amdgcn_cvt_scalef32_pk_fp4_f32' needs target feature
fp4-cvt-scale-insts`; the same line compiles for gfx950. No prize is left on the
table on this device; the SWAR path is the right fallback for the integer-dp4a design.

## 6. CEILING (ne=320 chunk) — PASS-WITH-CAVEATS

Residual at ne320 full (stacked): 1364.52 µs vs 1298.90 µs streaming floor at
643.3 GB/s → 65.6 µs (5.1%) excess, of which the SwiGLU pass is inside parts but
unitemised, and the parts themselves carry 115.5 µs (GU) + 53.1 µs (down) excess
over their floors — the full-vs-parts gap (§1) absorbs the rest in a way the report
does not explain. Maximum remaining upside on the chunk shape is bounded by
643.3 − 569.4 (parts-implied) ≈ +13%, and by full-call timing only +5%. Not worth
another round at ne=320; the open lever is at ne=8 (§7).

**H1 verdict (for completeness): FAIL as hypothesised, honestly reported.** Reviewer
SASS re-run: baseline and H1 `GU<39,false,false>` have *identical* instruction counts
(`global_load_b64`×20, `flat_load_u8`×4, `v_perm_b32`×64) — the compiler already
merges the byte loads; measured −0.44% (ne320 full) / −0.30% (ne8). Closed.

## 7. THE PRODUCTION SHAPE — the 80% gate judged at ne=8 (addendum)

**(a) Which shapes clear 80% of 643.3 GB/s (≥514.6 GB/s), stacked variant:**
ne320 full 612.4 (95.2% measured; 88.5% parts-implied) and ne320 GU 567.6 (88.2%),
ne320 down 573.0 (89.1%) clear it. **ne=8 production: full 408.5 (63.5%), GU 443.0
(68.9%), down 407.1 (63.3%) — none clears 80%.** H2 alone: only ne320 GU (86.6%)
clears; H3 alone: nothing. The schema gate ("≥80% **or** ≥+5% at unchanged output")
is met at ne=8 by improvement (+24.8% stacked, +13.8% H2, +11.2% H3) — not by level.

**(b) Why ne=8 trails ne=320 — arithmetic.** At the streaming floor, ne8 full
(20,889,600 B) takes 32.47 µs; measured 51.14 µs → **18.67 µs excess (57% over floor)**.
Decomposition from the parts (same reps): GU 31.44 µs (floor 21.65, excess 9.79),
down 17.11 µs (floor 10.82, excess 6.29), and full − (GU+down) = **+2.59 µs** for the
SwiGLU kernel plus two extra launch/drain boundaries. At ne320 the same excesses are
115/53 µs on a 1298.9 µs floor (5.1%) — fixed costs amortise; at ne=8 they are the
call. Three launches/grouped call (`launch_gu`, `swiglu_q8_1_entries_kernel`,
`launch_down`; live grouped :7054ff) and short rows (GU 160-dot, down 40-dot rows at
(80,8) grids = 640 blocks) leave latency exposed that the ne320 grid hides.

**(c) Reducible or fixed-cost-bound?** Largely bound, unlike GEMV only in degree.
GEMV closed AS UNWORTHY because its 2.15 µs/node overhead on 2–9 µs calls caps even a
perfect kernel below 80% (`opt-2-gemv.md:328-349`). Here a perfect-streaming kernel
plus 3 nodes × ~2.15 µs gives 32.47+6.45 = 38.9 µs ⇒ 537 GB/s = 83.5% — above 80%,
so it is *not* arithmetically closed. But hitting 80% requires ≤40.59 µs total, i.e.
≤8.12 µs excess over floor across both sub-kernels and the SwiGLU boundary combined,
against current part excesses of 9.79 µs (GU alone). The one identified lever —
fusing SwiGLU into GU on HIP (the `gu_swiglu_on()` path returns false under
`__HIPCC__`, live :4413) — is worth roughly the measured 2.59 µs gap (~+5% at ne8),
not the ~10.6 µs needed. Verdict: **practically fixed-cost/latency-bound for this
kernel family; no further tuning round is justified by the arithmetic.**

**(d) Recording**: MXFP4-39 is **PASS as an improvement (+73.7% chunk, +24.8%
production per-layer), FAIL against the ≥80%-of-peak level at the production shape**.
The 95.2% figure describes the ne=320 census chunk and must not be recorded as the
decode result; the production number is 408.5 GB/s = 63.5%.

## 8. Addendum (t11): H3 float-tree proof + bitwise end-to-end run

**(1) sub8 tree is identical, not merely close — and for down it is pre-existing machinery.**
Baseline TD39 down takes the generic warp path: `row_dot_multi<TD,GRP_NC,false,STAGE_TQ>`
(`iq_kernels_h23.cu:2573`) + `warp_sum` (`:888-892`: xor 16,8,4,2,1), scaled by `*sd` at
write (`:2576`). In `row_dot_multi` (`:1571`) lane L sums k=L, L+32, … over K=40 — lanes
0–7 get two terms (k, k+32), lanes 8–31 one term — then warp_sum's +16 step adds lane
(t+16)'s sole term. `row_dot_40_sub8` (`:1592-1639`) reproduces exactly this: same first
loop for t; `s16` = lane (t+16)'s sole call, `s = __fadd_rn(s, s16)`; `s8`/`s24` = lanes
(t+8)/(t+24), `s = __fadd_rn(s, __fadd_rn(s8, s24))` — warp_sum's +8 step, correctly
associated as ((t+t16)+(t8+t24)) since lane (t+8)'s +16 partner is (t+24); then xor 4,2,1
shuffles = warp_sum steps 4,2,1. No fast-math in the build flags (hipcc -O3 per
`build_variant.sh`; none in `build-hip/build.ninja`), and the shuffle adds have no product
to contract, so plain `+=` there and `__fadd_rn` in the ladder round identically.
The helper pre-exists in pristine (= live, md5-verified): `row_dot_40_sub8` at pristine:1569
with its own "bitwise identical addition tree to row_dot_multi" comment (:1583-84), branch
pristine:2341 covering TD20||TD40 only. `diff-h3` touches only the branch condition
(+`TD==39`) and `d_rows` for down — **no new down math**: TD39 instantiates the same template
with `Fmt<39>` (qk32/ipb2/step2, h23:828) having Fmt<20>'s shape constants (:826), and
`Split<39>::apply` delegates verbatim to `Split<20>::apply` (:1288). (The "Bitwise the same
sums" comments at h23:3630 and :4475 describe the CUDA-only trellis path — `tq_sub8_on()`
returns false under HIP, :3633 — and the cc6.0-only STRATA_DOWN_WS variant, `BUILT 0` on
HIP :4486; both reuse this same helper, but neither is the branch measured here.)
GU‑sub16 *is* new code (`row_dot_160_sub16`), tree-mirroring the same argument over 160
dots; it is covered by (2) below including NC=2,3,4 entry ladders.

**(2) Bitwise end-to-end (baseline vs variant, production dispatch).** Reviewer probe
(`/tmp/rev1_e2e.cu`, outside the tree) linked against the worker's baseline/h2/h3/h23
archives + live core (worker's exact link line), run under flock, load 0.26. It calls the
production `native_expert_grouped` (39/39, 2560×640) in full and GU‑only modes and dumps
raw down-out + kernel `hq` + gate/up scratch for 8 configs: ne1; ne1 (expert 7, tok 2);
ne8 production (toks 0–3); 1 group×3 entries scrambled dst/tok; 1×5 (GRP_NC 4+1 tail);
1×4; 2 groups×2; ne320 chunk — 346 entries total, exponent corners 0/1/170/200 injected on
expert 1. **All four output files are byte-identical: 5,563,902 B, sha256
`8a6340de1264ad36e34a92b7edde268c8295b8382f0aefbd7f9b46158dcc7b7a`** (99.8% of floats
non-zero — non-degenerate). H2‑alone and H3‑alone are each bitwise equal to baseline,
so bitwise parity is attributable per-change, not just for the stack. Scope note: this is
the changed unit (grouped expert layer: GU + SwiGLU + quantize + down) end-to-end on
synthetic production-shaped data, not a full transformer forward on real pack weights;
§2's caveat is accordingly narrowed, and adoption condition (2) below now needs only the
landed-build/engine-level confirmation, not a first proof.

## Recomputed medians (reviewer, from raw reps; GB/s and % of 643.3)

| Exp | Shape | Baseline | Variant | Δ% |
|---|---|---:|---:|---:|
| h1 | ne320 full | 354.86 (55.2%) | 353.31 (54.9%) | −0.44 |
| h1 | ne8 full | 329.69 (51.2%) | 328.71 (51.1%) | −0.30 |
| h2 | ne320 full | 354.47 (55.1%) | 481.36 (74.8%) | +35.80 |
| h2 | ne320 GU / down | 399.29 (62.1%) / 272.36 (42.3%) | 557.34 (86.6%) / 330.69 (51.4%) | +39.6 / +21.4 |
| h2 | ne8 full | 329.36 (51.2%) | 374.82 (58.3%) | +13.80 |
| h3 | ne320 full | 352.29 (54.8%) | 447.53 (69.6%) | +27.04 |
| h3 | ne320 GU / down | 397.96 (61.9%) / 269.89 (42.0%) | 410.54 (63.8%) / 449.75 (69.9%) | +3.16 / +66.64 |
| h3 | ne8 full / GU | 327.26 (50.9%) / 417.53 (64.9%) | 363.74 (56.5%) / 400.14 (62.2%) | +11.15 / −4.16 |
| **h23** | **ne320 full** | 352.59 (54.8%) | **612.37 (95.2%)** | **+73.68** |
| h23 | ne320 GU / down | 397.85 (61.8%) / 268.52 (41.7%) | 567.60 (88.2%) / 573.04 (89.1%) | +42.67 / +113.41 |
| **h23** | **ne8 full (prod)** | 327.44 (50.9%) | **408.49 (63.5%)** | **+24.75** |
| h23 | ne8 GU / down | 417.68 (64.9%) / 248.43 (38.6%) | 443.01 (68.9%) / 407.05 (63.3%) | +6.07 / +63.85 |

Controls (both arms, all exps): 638.0–638.3 GB/s. Max load: h1 1.78, h2 1.94,
h3 3.30, h23 2.34 (nothing PROVISIONAL). Oracle metrics identical on all arms (§2).

Per-item verdicts (schema order): Validity PASS-WITH-CAVEATS · Stub PASS ·
Attribution PASS (one TU object differs; stack components measured singly first) ·
Correctness PASS-WITH-CAVEATS · Arithmetic PASS (exact) · Ceiling PASS-WITH-CAVEATS.

## Should this be adopted?

Yes — adopt H2 + H3‑down, recording the result honestly as +24.8% at the ne=8
production shape (63.5% of peak, below the 80% level gate) and 95.2%/88.5%
(measured/parts-implied) on the ne=320 chunk, provided that before it ships:
(1) the `diff-h23` changes land in live `src/kernels/cuda/iq_kernels.cu` (pristine
copy is md5-identical to live, so the diff applies as-is; confirm no SYCL twin carries
`Split<39>` — grep found none in `sycl/src/kernels/cuda/iq_kernels.dp.cpp`) and every
backend the file touches is rebuilt per CONTRIBUTING; (2) the landed build passes the
engine's own multi-expert parity (`iq_multi_parity`/`verify` paths) including ne
tails and a real pack (grouped-layer bitwise parity is now proven in §8(2); the
bench oracle's one-expert coverage caveat in §2 is thereby narrowed, not removed); (3) the exact
shipping combination is A/B'd same-session at ne=8 — GU‑sub16 measured −4.16% on
ne8 GU alone (H3 session) and only cross-session-positive in the stack, so either
land H2+H3‑down without it or prove it non-negative at ne8 in the landed build;
(4) the exhaustive `mxfp4_cvt_word` test is landed as a regression test (it is
currently only a claim in the report; reviewer simulation found bad=0); and
(5) the 80%-at-production question is closed as fixed-cost-bound per §7(c) rather
than left implying the chunk number applies to decode.
