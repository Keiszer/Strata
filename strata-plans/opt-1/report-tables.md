# opt-1 — MXFP4-39 decode grouped experts: H1/H2/H3 experiments

Device 0 only (RX 9070, gfx1201). Denominator 643.3 GB/s (measured read peak, `format-census.md`).
Baseline (proven, `fmt-bench.md`, T=1): full grouped ne=320 **353.1 GB/s = 54.9%**,
GU-only 402.7 = 62.6%, down-only 275.5 = 42.8%; production per-layer ne=8 full 332.0 = 51.6%.
Gate for this task: full-call ≥80% (≥515 GB/s) **or** ≥+5% improvement at unchanged output.

## Method (same for every experiment)

- Worktree only: `/var/home/aaltamirano/strata-plans/opt-1-work/`. Live tree `src/` untouched
  (verified with `git status`: no `src/` changes; live `build-hip/libstrata_kernels.a` md5
  unchanged and identical to the copied baseline archive).
- Per experiment: copied the live archive, compiled the modified TU copy with the exact
  DEFINES/INCLUDES/FLAGS from `build-hip/build.ninja` for `iq_kernels.cu.o` (hipcc from
  `_rocm_sdk_devel`, `--offload-arch=gfx1201`, plus `-I src/kernels/cuda` so the quote-include
  `s26_tsum.cuh` resolves from the copy), `ar r` the object into the copied archive, linked a
  copy of the reused harness (`wt-fmt-bench/strata-plans/fmt-bench/fmt_bench.cu`, compiled once,
  unmodified) against that archive + live `libstrata_core.a`. No new benchmark was written;
  `run_abba.py` is only a driver around that binary.
- Every GPU run: `flock -w 3600 /var/home/aaltamirano/strata-bench.lock`, `env -i` with only
  PATH/HOME/LD_LIBRARY_PATH (the prescribed ROCm libs), device 0 (binary refuses non-gfx1201).
  Load1m recorded before/after every invocation and inside every rep by the harness.
  **Maximum load seen in any arm: 3.30 → nothing is PROVISIONAL.**
- Counterbalanced ABBA: sequence B,V,V,B (×2 rounds for H2/H3/stacked = 8 invocations,
  B,V,V,B,B,V,V,B), 5 reps per invocation → 20 reps/arm (H1: 1 round = 4 invocations, 10 reps/arm).
  Every raw rep is kept in `results/<exp>-summary.json` and reproduced in the tables below.
- SASS counts from `llvm-objdump` on the extracted gfx1201 code object of each variant object.

Modified sources (copies; diffs in `logs/diff-h1.txt`, `diff-h2.txt`, `diff-h3.txt`, `diff-h23.txt`):
`opt-1-work/src/iq_kernels_h1.cu`, `_h2.cu`, `_h3.cu`, `_h23.cu` (pristine copy alongside).

## H1 — byte-granular weight loads: FAIL (compiler already emits wide loads; measured no-op)

Mechanism tried: `Split<39>::load` (live `iq_kernels.cu:1259-1269`) replaced the two
`get_int_b1` byte assemblies with one 8-byte `__builtin_memcpy` load of the lane's half-block
(`iq_kernels_h1.cu:1265-1271`), table lookup unchanged.

Evidence it cannot work as posed — baseline SASS for `native_gu_multi_kernel<39,false,false>`
(1269 lines): `global_load_b64`×20, `flat_load_b64`×4, `flat_load_u8`×4, `global_load_b32`×10,
`v_perm_b32`×64, `v_dot4`×40 (static counts over the unrolled NC=1..4 bodies).
The source-level byte loads are already merged by the compiler into b64 weight loads;
the only byte load is the 1-byte E8M0 scale. Per 32 weights a lane already issues
**1×B64 weight load + 1×U8 scale** before and after (H1 SASS counts identical:
64 perm, same load counts, 1277 lines). Sectors: a warp's B64 weight load covers
16 blocks × 17 B = 272 B contiguous = 9×32 B sectors for 256 B useful in that instruction;
across the 5 iterations of a GU row every byte is used exactly once, so DRAM sector
efficiency over the row is ~100% (1,360 B contiguous). There is no sector waste to reclaim
and no load-instruction saving left at this lane mapping. A lane-remap to multi-block
vector loads would change the summation order and, by the instruction mix above
(12 v_perm + 4 v_dot4 + ~6 activation loads per 32 weights), could save at most the
1 weight-load issue slot — bounded well under the 5% gate. **H1 closed by measurement.**

ABBA result (10 reps/arm): full 354.86 → 353.31 GB/s (−0.44%), GU −0.56%, down +0.06% —
noise around zero, as the identical SASS predicts. Parity: identical bytes/table →
bitwise; oracle metrics identical (below).

## H2 — table-lookup arithmetic: PASS (+35.8% full alone)

Native-instruction branch first, closed with evidence: ROCm's
`amd_hip_fp4.h` guards every `__builtin_amdgcn_cvt_scalef32_pk_fp4_*` /
`cvt_scalef32_pk_f16_fp4` use to `#if __gfx950__`. Compiling those builtins for gfx1201 fails:
`error: '__builtin_amdgcn_cvt_scalef32_pk_f16_fp4' needs target feature fp4-cvt-scale-insts`
(same for `..._pk_fp4_f32`). There is no FP4 convert instruction reachable on gfx1201.

v_perm branch (measured): `get_int_from_table_16` (live `:67-92`) costs 6 `v_perm` per
8 nibbles = 12 per 32 weights. MXFP4's table is magnitude+sign only
(`kvalues_mxfp4` = {0,1,2,3,4,6,8,12,0,−1,−2,−3,−4,−6,−8,−12}), so
`mxfp4_cvt_word` (`iq_kernels_h2.cu:1266`, used at `:1282` in `Split<39>::load`) does
1 `v_perm` per 4 nibbles for the magnitude (mag table in 2 words) and applies the sign
with SWAR negation in a biased representation
(`(mag|0x80808080) − (signmask & (mag<<1))`, then `^0x80808080`; no cross-byte carries
because mag ≤ 12 and the biased value ≥ 116). Cost: **2 v_perm + ~8 ALU per 8 nibbles**
instead of 6 v_perm. SASS: `v_perm_b32` static count in GU39 64 → 16 (dynamics 12 → 4
per 32 weights), loads unchanged, function 1269 → 1058 lines (down 1617 → 1440).

Parity: values are the exact table integers. Exhaustive device test of `mxfp4_cvt_word`
over all 65,536 four-nibble words (both nibble placements used in the kernel): **bad=0**.
Harness oracle metrics identical to baseline in every invocation (GU 3.39632e-07,
down 3.72424e-07) → bitwise-identical output.

ABBA result (20 reps/arm): full 354.47 → **481.36 GB/s (+35.80%, 74.83% of peak)**,
GU 399.29 → 557.34 (+39.58%, 86.64%), down 272.36 → 330.69 (+21.42%, 51.41%),
ne8 full 329.36 → 374.82 (+13.80%, 58.26%). Passes the gate by improvement
(+35.8% ≥ +5%) though not by the 80% level alone.

## H3 — sub-warp rows (down sub8 + GU sub16): PASS (+27.0% full alone, down-driven)

Mechanisms, both reusing the proven sub-warp patterns already in the file:

1. **Down 8-lane rows.** `native_down_multi_kernel`'s sub8 branch (live `:2379` in the copy;
   `row_dot_40_sub8` at live `:1569`, bitwise tree for K=40) covered TD 20/40 but not 39.
   Added `TD == 39` to the branch condition (`iq_kernels_h3.cu:2418`) and `d_type == 39 → 32`
   rows/block in the grid computation (`:7156`), so the down grid goes from (320,NE) to
   (80,NE): 4 rows/warp instead of 1, and the per-block `hq` LDS staging (720 B, two
   `iq_sync_lds` barriers) is repeated by 80 blocks per group-row instead of 320
   (staging traffic 73.7 MB → 18.4 MB per ne=320 call, barriers 102,400 → 25,600).
   `STRATA_DOWN_WS` (live `:4392`, `STRATA_DOWN_WS_BUILT 0` on HIP) was **not** ported —
   its staged-rows idea is already realised by this branch; the WS variant's PTX `vmad`
   body has no HIP form.
2. **GU 16-lane rows for 160 dots.** New `row_dot_160_sub16` (`iq_kernels_h3.cu:1749`,
   bitwise tree: lane t keeps lanes t and t+16's five calls each, then `__fadd_rn` +
   xor 8,4,2,1), a `TG==39 && dots==160` branch in `native_gu_multi_kernel` (`:2145`),
   `launch_gu` local condition relaxed for 39/160 (`:4284` in live numbering), and
   `gu_rows=16` for gu_type 39 in `native_expert_grouped` (`:7029`), so the GU grid goes
   from (160,NE) to (80,NE).

Parity for both: the sub-warp helpers are constructed to reproduce `row_dot_multi`'s
exact summation tree (same lane-to-call assignment, same `__fadd_rn` order), and the
harness oracle metrics are identical to baseline in every invocation → bitwise output.

ABBA result (20 reps/arm): full 352.29 → **447.53 GB/s (+27.04%, 69.57%)**,
down 269.89 → 449.75 (**+66.64%, 69.91%**), GU 397.96 → 410.54 (+3.16%, ne8 GU −4.16%).
Honest attribution: the down sub8 change is the win; the GU sub16 change alone is
approximately neutral (perm-bound, and halving the block count costs latency hiding).
Passes the gate by improvement (+27.0%).

## Stacked probe H2+H3 (attribution already established above; not a substitute for it)

Applying both measured changes together (`iq_kernels_h23.cu` = H3 + H2 edits):

- ne320 full: 352.59 → **612.37 GB/s (+73.68%, 95.19% of 643.3)** — passes both gate forms.
- ne320 GU: 397.85 → 567.60 (+42.67%, 88.23%). ne320 down: 268.52 → 573.04 (+113.41%, 89.08%).
- ne8 (production per-layer) full: 327.44 → 408.49 (+24.75%, 63.50%); ne8 down +63.85%.
  The ne8 shape remains below the ne320 percentage because of the fixed 3-launch /
  SwiGLU overhead at 62.9 µs scale (fmt-bench inefficiency #7), which none of H1–H3 addresses.

Ceiling sanity: GU and down separately at 88–89% of the streaming peak with the full call
at 95.2% is consistent (the full call also reads the same weights through both kernels
back-to-back at high occupancy; the denominator is a prior-session best-of-3 read and the
same-session control median here is 638 GB/s in both arms, so 95.2% reads as
"at the streaming limit", exactly as fmt-bench treated Q8_0's 104%).

## Symbol + launch evidence (stub guard)

`nm -C` on every linked binary shows the device symbols with `__device_stub__` twins, e.g.
baseline: `native_gu_multi_kernel<39,false,false>` (d) + stub (t),
`native_down_multi_kernel<39,true,false>` (d) + stub (t); H3/stacked additionally launch
`native_gu_multi_kernel<39,false,true>`. (In the baseline the down kernel already launches
the `<39,true,false>` instantiation — `launch_down` at live `:4372-4373` — but its sub8
branch excluded type 39, so it fell through to the warp-per-row path; fmt-bench's
"<39,false,false>" label names the other compiled instantiation.) Launch is proven per
invocation by the harness itself: `mxfp4_gu_vs_cpu` and `mxfp4_down_vs_cpu` checks pass
(ok=true) against the independent CPU oracle before any timing, grids are the production
grids ((160,NE)/(320,NE) baseline; (80,NE)/(80,NE) H3/stacked), and every rep's output
buffers are the ones those checks validated. No number in this report comes from a stub
(cf. `folded-build-defect.md`; the folded TU is untouched and unused here).
Full nm output: `logs/nm-all.txt`. SASS counts: `logs/sass-all.txt`.

## Parity summary

All four experiments: `mxfp4_gu_vs_cpu` metric **3.39632e-07** and `mxfp4_down_vs_cpu`
**3.72424e-07**, ok=true, in **every** invocation of **every** arm — byte-identical strings
to the baseline arm. Combined with (a) H1/H2 producing the exact same integer dequant
values (H2 exhaustive test bad=0) and (b) H3's sub-warp trees reproducing
`row_dot_multi`'s addition order exactly, the outputs are bitwise identical to baseline;
no max_abs justification is needed because no arithmetic changed.

## Verdict

- **H1: FAIL** — measured −0.44% (full); SASS proves the compiler already emits the wide
  loads, so there is no byte-load cost left to remove at this mapping. Closed.
- **H2: PASS** — +35.8% full alone (481.4 GB/s, 74.8%), GU at 86.6% of peak.
  Native FP4 cvt instructions do not exist on gfx1201 (gfx950-gated, compile-proven absent);
  the 1-perm+SWAR-sign lookup is the v_perm improvement the hypothesis asked for.
- **H3: PASS** — +27.0% full alone (447.5 GB/s, 69.6%), down +66.6% from sub8 rows;
  GU sub16 component neutral on its own.
- **H2+H3 stacked: PASS both gate forms** — 612.4 GB/s = **95.2% of 643.3** (+73.7% vs the
  session baseline 352.6; the proven fmt-bench baseline is 353.1 = 54.9%).
  Recommended adoption: H2 (`mxfp4_cvt_word` in `Split<39>::load`) + H3-down
  (TD==39 in the sub8 branch + d_rows 32). The GU sub16 half of H3 adds ~+1.8% GU in the
  stack (557.3 H2-only vs 567.6 stacked, different sessions — treat as suggestive, not
  proven) and −4% at ne8 alone; adopt it only with the down change or drop it on review.

## Raw numbers

All medians below were recomputed from the raw reps shown (driver uses
`statistics.median`). Machine-readable source: `results/h1-summary.json`,
`h2-summary.json`, `h3-summary.json`, `h23-summary.json` (+ per-invocation jsonl under
`results/<exp>-seq*/`). Bytes/call: ne320 full 835,584,000 (GU 557,056,000 + down 278,528,000);
ne8 full 20,889,600. T=1 throughout.


### h1 — ABBA order: h1-seq0-baseline → h1-seq1-variant → h1-seq2-variant → h1-seq3-baseline (reps/invocation=5, 10 reps/arm)

| shape | baseline median GB/s (%peak) | variant median GB/s (%peak) | Δ% |
|---|---:|---:|---:|
| ne320 full (gate) | 354.86 (55.16%) | 353.31 (54.92%) | -0.44% |
| ne320 GU-only | 399.25 (62.06%) | 397.02 (61.72%) | -0.56% |
| ne320 down-only | 272.29 (42.33%) | 272.45 (42.35%) | +0.06% |
| ne8 full (prod) | 329.69 (51.25%) | 328.71 (51.10%) | -0.30% |
| ne8 GU-only | 419.82 (65.26%) | 417.67 (64.93%) | -0.51% |
| ne8 down-only | 249.54 (38.79%) | 249.80 (38.83%) | +0.10% |

Raw reps (GB/s, in invocation order B,V,V,B… as concatenated by the driver; medians recomputed with statistics.median):

- ne320 full (gate) / baseline: median 354.858 GB/s (55.162%), µs median 2354.71, n=10, load_max=1.77, provisional=False, bytes/call=835584000
  reps: 388.7, 391.4, 355.6, 350.8, 350.3, 389.6, 388.1, 354.1, 351.0, 347.3
- ne320 full (gate) / variant: median 353.307 GB/s (54.921%), µs median 2365.04, n=10, load_max=1.78, provisional=False, bytes/call=835584000
  reps: 387.5, 382.2, 353.5, 352.5, 348.7, 387.0, 380.4, 353.1, 348.8, 348.6
- ne320 GU-only / baseline: median 399.251 GB/s (62.063%), µs median 1395.25, n=10, load_max=1.77, provisional=False, bytes/call=557056000
  reps: 399.0, 399.5, 399.9, 399.7, 399.3, 398.2, 399.2, 399.2, 398.9, 399.5
- ne320 GU-only / variant: median 397.015 GB/s (61.715%), µs median 1403.11, n=10, load_max=1.78, provisional=False, bytes/call=557056000
  reps: 395.6, 398.2, 397.9, 397.1, 397.3, 396.3, 396.8, 396.9, 397.3, 396.3
- ne320 down-only / baseline: median 272.294 GB/s (42.328%), µs median 1022.89, n=10, load_max=1.77, provisional=False, bytes/call=278528000
  reps: 275.6, 272.4, 272.5, 272.6, 272.6, 271.4, 272.1, 271.9, 268.7, 269.5
- ne320 down-only / variant: median 272.454 GB/s (42.353%), µs median 1022.29, n=10, load_max=1.78, provisional=False, bytes/call=278528000
  reps: 275.5, 272.6, 272.3, 266.8, 273.6, 274.9, 265.7, 270.8, 272.7, 272.1
- ne8 full (prod) / baseline: median 329.686 GB/s (51.249%), µs median 63.36, n=10, load_max=1.77, provisional=False, bytes/call=20889600
  reps: 329.7, 330.4, 330.1, 329.8, 329.7, 328.5, 329.8, 329.0, 329.2, 329.2
- ne8 full (prod) / variant: median 328.705 GB/s (51.097%), µs median 63.55, n=10, load_max=1.78, provisional=False, bytes/call=20889600
  reps: 328.3, 329.3, 328.9, 329.0, 329.0, 328.3, 328.7, 328.7, 328.4, 328.7
- ne8 GU-only / baseline: median 419.822 GB/s (65.261%), µs median 33.17, n=10, load_max=1.77, provisional=False, bytes/call=13926400
  reps: 424.7, 419.9, 419.8, 420.0, 420.3, 423.6, 419.5, 418.7, 419.0, 419.2
- ne8 GU-only / variant: median 417.675 GB/s (64.927%), µs median 33.34, n=10, load_max=1.78, provisional=False, bytes/call=13926400
  reps: 422.6, 418.0, 417.7, 417.9, 417.6, 422.0, 417.4, 417.1, 417.1, 417.7
- ne8 down-only / baseline: median 249.538 GB/s (38.790%), µs median 27.90, n=10, load_max=1.77, provisional=False, bytes/call=6963200
  reps: 247.1, 249.9, 249.7, 249.9, 249.7, 246.4, 249.8, 249.4, 249.3, 249.0
- ne8 down-only / variant: median 249.799 GB/s (38.831%), µs median 27.88, n=10, load_max=1.78, provisional=False, bytes/call=6963200
  reps: 247.3, 250.1, 250.2, 250.1, 249.9, 247.1, 250.0, 249.6, 249.7, 249.4

- baseline positive control: median 638.177 GB/s, reps: 637.8, 638.1, 643.2, 638.0, 638.3, 638.3
- variant positive control: median 638.162 GB/s, reps: 640.8, 637.8, 638.2, 638.1, 638.2, 638.1

### h2 — ABBA order: h2-seq0-baseline → h2-seq1-variant → h2-seq2-variant → h2-seq3-baseline → h2-seq4-baseline → h2-seq5-variant → h2-seq6-variant → h2-seq7-baseline (reps/invocation=5, 20 reps/arm)

| shape | baseline median GB/s (%peak) | variant median GB/s (%peak) | Δ% |
|---|---:|---:|---:|
| ne320 full (gate) | 354.47 (55.10%) | 481.36 (74.83%) | +35.80% |
| ne320 GU-only | 399.29 (62.07%) | 557.34 (86.64%) | +39.58% |
| ne320 down-only | 272.36 (42.34%) | 330.69 (51.41%) | +21.42% |
| ne8 full (prod) | 329.36 (51.20%) | 374.82 (58.26%) | +13.80% |
| ne8 GU-only | 419.41 (65.20%) | 470.10 (73.08%) | +12.09% |
| ne8 down-only | 249.37 (38.76%) | 294.68 (45.81%) | +18.17% |

Raw reps (GB/s, in invocation order B,V,V,B… as concatenated by the driver; medians recomputed with statistics.median):

- ne320 full (gate) / baseline: median 354.466 GB/s (55.101%), µs median 2357.31, n=20, load_max=1.94, provisional=False, bytes/call=835584000
  reps: 394.5, 391.7, 356.0, 351.0, 350.4, 391.7, 391.0, 354.7, 351.5, 349.6, 389.1, 388.6, 354.2, 349.7, 349.3, 392.4, 388.1, 353.3, 348.8, 347.1
- ne320 full (gate) / variant: median 481.364 GB/s (74.827%), µs median 1735.87, n=20, load_max=1.93, provisional=False, bytes/call=835584000
  reps: 493.3, 499.4, 482.6, 458.4, 453.9, 492.1, 499.3, 481.6, 457.3, 453.3, 491.8, 498.3, 481.2, 456.5, 452.6, 492.6, 497.4, 480.0, 455.2, 451.3
- ne320 GU-only / baseline: median 399.290 GB/s (62.069%), µs median 1395.12, n=20, load_max=1.94, provisional=False, bytes/call=557056000
  reps: 399.8, 400.2, 401.2, 400.4, 400.4, 398.7, 399.2, 400.0, 399.6, 399.2, 401.6, 398.8, 399.4, 398.3, 404.2, 397.6, 399.1, 398.7, 398.6, 398.5
- ne320 GU-only / variant: median 557.339 GB/s (86.637%), µs median 999.49, n=20, load_max=1.93, provisional=False, bytes/call=557056000
  reps: 562.7, 559.0, 558.1, 558.0, 558.0, 562.1, 557.9, 556.9, 556.0, 555.6, 561.6, 557.6, 555.6, 555.5, 556.4, 560.6, 557.0, 555.5, 555.5, 556.1
- ne320 down-only / baseline: median 272.359 GB/s (42.338%), µs median 1022.65, n=20, load_max=1.94, provisional=False, bytes/call=278528000
  reps: 275.7, 272.8, 272.5, 272.8, 273.1, 275.1, 269.6, 272.2, 269.7, 272.2, 274.9, 267.7, 272.4, 272.1, 272.3, 274.1, 268.9, 271.8, 263.0, 272.5
- ne320 down-only / variant: median 330.689 GB/s (51.405%), µs median 842.27, n=20, load_max=1.93, provisional=False, bytes/call=278528000
  reps: 327.1, 331.5, 331.7, 331.3, 330.8, 325.8, 331.2, 331.4, 331.2, 330.8, 325.6, 330.1, 330.6, 330.7, 330.8, 324.7, 330.0, 330.7, 330.1, 330.5
- ne8 full (prod) / baseline: median 329.364 GB/s (51.199%), µs median 63.42, n=20, load_max=1.94, provisional=False, bytes/call=20889600
  reps: 330.1, 331.0, 330.5, 330.1, 330.4, 329.3, 330.0, 329.7, 329.4, 329.4, 328.7, 329.4, 329.1, 329.0, 328.4, 327.6, 328.0, 327.5, 327.3, 327.8
- ne8 full (prod) / variant: median 374.818 GB/s (58.265%), µs median 55.73, n=20, load_max=1.93, provisional=False, bytes/call=20889600
  reps: 373.9, 375.5, 375.3, 375.1, 374.8, 373.5, 375.5, 375.0, 374.7, 374.5, 373.2, 375.0, 375.0, 374.8, 374.9, 372.9, 374.9, 374.7, 374.7, 374.9
- ne8 GU-only / baseline: median 419.405 GB/s (65.196%), µs median 33.21, n=20, load_max=1.94, provisional=False, bytes/call=13926400
  reps: 424.8, 419.2, 420.3, 420.5, 420.0, 425.1, 419.2, 419.6, 419.7, 420.0, 423.7, 418.8, 418.8, 419.1, 419.1, 422.5, 418.1, 417.3, 417.0, 417.6
- ne8 GU-only / variant: median 470.105 GB/s (73.077%), µs median 29.62, n=20, load_max=1.93, provisional=False, bytes/call=13926400
  reps: 473.0, 471.0, 470.5, 470.4, 470.4, 472.8, 470.1, 469.3, 469.7, 470.1, 472.2, 470.3, 469.3, 469.9, 469.9, 472.1, 469.4, 469.2, 468.8, 469.7
- ne8 down-only / baseline: median 249.373 GB/s (38.765%), µs median 27.92, n=20, load_max=1.94, provisional=False, bytes/call=6963200
  reps: 247.3, 250.1, 249.8, 249.6, 249.9, 247.0, 249.5, 249.8, 249.5, 249.4, 247.0, 249.4, 249.4, 249.3, 249.0, 245.9, 249.1, 248.8, 248.7, 248.2
- ne8 down-only / variant: median 294.682 GB/s (45.808%), µs median 23.63, n=20, load_max=1.93, provisional=False, bytes/call=6963200
  reps: 294.8, 295.3, 295.2, 295.4, 295.4, 294.5, 294.8, 295.1, 294.5, 294.8, 293.7, 294.9, 294.2, 294.6, 293.8, 293.0, 294.8, 293.9, 294.3, 294.0

- baseline positive control: median 638.158 GB/s, reps: 637.7, 638.1, 640.3, 638.2, 638.1, 637.8, 640.5, 638.4, 638.1, 640.6, 638.0, 641.1
- variant positive control: median 638.101 GB/s, reps: 637.7, 640.0, 637.9, 640.4, 638.1, 637.8, 638.0, 638.2, 640.7, 638.1, 637.7, 638.2

### h3 — ABBA order: h3-seq0-baseline → h3-seq1-variant → h3-seq2-variant → h3-seq3-baseline → h3-seq4-baseline → h3-seq5-variant → h3-seq6-variant → h3-seq7-baseline (reps/invocation=5, 20 reps/arm)

| shape | baseline median GB/s (%peak) | variant median GB/s (%peak) | Δ% |
|---|---:|---:|---:|
| ne320 full (gate) | 352.29 (54.76%) | 447.53 (69.57%) | +27.04% |
| ne320 GU-only | 397.96 (61.86%) | 410.54 (63.82%) | +3.16% |
| ne320 down-only | 269.89 (41.95%) | 449.75 (69.91%) | +66.64% |
| ne8 full (prod) | 327.26 (50.87%) | 363.74 (56.54%) | +11.15% |
| ne8 GU-only | 417.53 (64.90%) | 400.14 (62.20%) | -4.16% |
| ne8 down-only | 248.03 (38.56%) | 352.84 (54.85%) | +42.26% |

Raw reps (GB/s, in invocation order B,V,V,B… as concatenated by the driver; medians recomputed with statistics.median):

- ne320 full (gate) / baseline: median 352.289 GB/s (54.763%), µs median 2371.87, n=20, load_max=3.17, provisional=False, bytes/call=835584000
  reps: 390.0, 386.0, 353.6, 349.1, 347.2, 389.2, 383.5, 352.4, 346.6, 346.3, 389.4, 382.7, 352.2, 344.6, 346.6, 391.3, 382.4, 351.4, 345.1, 343.3
- ne320 full (gate) / variant: median 447.531 GB/s (69.568%), µs median 1867.11, n=20, load_max=3.30, provisional=False, bytes/call=835584000
  reps: 470.3, 488.0, 452.1, 434.0, 429.1, 472.1, 484.7, 448.6, 433.9, 428.8, 475.0, 487.4, 446.4, 431.0, 428.7, 461.1, 481.4, 445.5, 430.7, 427.9
- ne320 GU-only / baseline: median 397.963 GB/s (61.863%), µs median 1399.77, n=20, load_max=3.17, provisional=False, bytes/call=557056000
  reps: 398.0, 399.1, 398.9, 398.6, 399.2, 396.9, 398.1, 398.1, 403.0, 398.1, 396.6, 397.8, 397.7, 402.7, 397.3, 397.2, 397.8, 397.9, 397.8, 397.9
- ne320 GU-only / variant: median 410.545 GB/s (63.819%), µs median 1356.87, n=20, load_max=3.30, provisional=False, bytes/call=557056000
  reps: 409.8, 411.3, 410.9, 411.0, 411.2, 409.8, 410.7, 410.6, 422.8, 410.0, 409.9, 410.7, 410.3, 410.2, 410.5, 409.4, 410.7, 416.1, 410.2, 410.1
- ne320 down-only / baseline: median 269.891 GB/s (41.954%), µs median 1032.03, n=20, load_max=3.17, provisional=False, bytes/call=278528000
  reps: 274.3, 268.3, 272.0, 271.5, 271.7, 273.2, 265.8, 265.8, 268.6, 268.5, 268.1, 261.0, 272.7, 262.7, 272.6, 273.2, 262.9, 271.2, 262.8, 271.4
- ne320 down-only / variant: median 449.749 GB/s (69.913%), µs median 619.30, n=20, load_max=3.30, provisional=False, bytes/call=278528000
  reps: 459.4, 452.5, 449.9, 449.6, 448.6, 459.9, 454.1, 450.8, 449.3, 449.5, 459.5, 452.2, 449.3, 448.3, 448.2, 459.3, 452.2, 447.6, 448.2, 448.6
- ne8 full (prod) / baseline: median 327.262 GB/s (50.872%), µs median 63.83, n=20, load_max=3.17, provisional=False, bytes/call=20889600
  reps: 328.4, 329.1, 328.9, 328.8, 328.5, 327.1, 327.5, 327.0, 327.7, 327.4, 327.1, 327.5, 327.2, 327.2, 326.9, 326.6, 327.3, 326.8, 326.5, 326.6
- ne8 full (prod) / variant: median 363.740 GB/s (56.543%), µs median 57.43, n=20, load_max=3.28, provisional=False, bytes/call=20889600
  reps: 362.3, 365.0, 364.5, 364.5, 364.2, 362.0, 364.6, 364.4, 363.5, 363.8, 361.6, 364.0, 363.6, 363.7, 363.2, 361.8, 364.1, 363.4, 363.1, 363.8
- ne8 GU-only / baseline: median 417.531 GB/s (64.905%), µs median 33.35, n=20, load_max=3.17, provisional=False, bytes/call=13926400
  reps: 423.2, 419.4, 419.2, 419.0, 419.7, 422.6, 417.6, 416.5, 416.5, 417.9, 422.5, 417.5, 416.7, 416.6, 416.8, 422.0, 416.4, 415.0, 415.6, 416.1
- ne8 GU-only / variant: median 400.143 GB/s (62.202%), µs median 34.80, n=20, load_max=3.28, provisional=False, bytes/call=13926400
  reps: 403.3, 400.2, 400.1, 400.5, 400.1, 403.6, 399.8, 400.1, 400.3, 400.6, 402.7, 399.7, 399.8, 400.2, 400.0, 402.4, 399.6, 399.8, 400.0, 399.6
- ne8 down-only / baseline: median 248.027 GB/s (38.555%), µs median 28.07, n=20, load_max=3.17, provisional=False, bytes/call=6963200
  reps: 246.2, 249.6, 249.2, 249.2, 249.1, 245.1, 248.3, 248.5, 247.9, 248.2, 245.0, 248.0, 248.8, 248.1, 248.0, 244.7, 247.4, 247.8, 247.8, 247.1
- ne8 down-only / variant: median 352.843 GB/s (54.849%), µs median 19.73, n=20, load_max=3.28, provisional=False, bytes/call=6963200
  reps: 346.5, 352.6, 353.5, 353.4, 353.1, 346.3, 352.3, 354.1, 354.7, 353.9, 346.1, 351.7, 353.5, 353.1, 352.2, 345.6, 351.7, 353.4, 353.4, 352.0

- baseline positive control: median 638.323 GB/s, reps: 638.1, 638.2, 638.5, 638.3, 638.3, 638.3, 639.9, 640.4, 638.3, 638.7, 637.9, 638.6
- variant positive control: median 638.189 GB/s, reps: 637.8, 638.3, 638.2, 638.0, 638.3, 638.2, 638.2, 637.9, 638.3, 640.5, 637.7, 638.2

### h23 — ABBA order: h23-seq0-baseline → h23-seq1-variant → h23-seq2-variant → h23-seq3-baseline → h23-seq4-baseline → h23-seq5-variant → h23-seq6-variant → h23-seq7-baseline (reps/invocation=5, 20 reps/arm)

| shape | baseline median GB/s (%peak) | variant median GB/s (%peak) | Δ% |
|---|---:|---:|---:|
| ne320 full (gate) | 352.59 (54.81%) | 612.37 (95.19%) | +73.68% |
| ne320 GU-only | 397.85 (61.84%) | 567.60 (88.23%) | +42.67% |
| ne320 down-only | 268.52 (41.74%) | 573.04 (89.08%) | +113.41% |
| ne8 full (prod) | 327.44 (50.90%) | 408.49 (63.50%) | +24.75% |
| ne8 GU-only | 417.68 (64.93%) | 443.01 (68.87%) | +6.07% |
| ne8 down-only | 248.43 (38.62%) | 407.05 (63.28%) | +63.85% |

Raw reps (GB/s, in invocation order B,V,V,B… as concatenated by the driver; medians recomputed with statistics.median):

- ne320 full (gate) / baseline: median 352.591 GB/s (54.810%), µs median 2369.84, n=20, load_max=2.34, provisional=False, bytes/call=835584000
  reps: 384.3, 386.5, 353.6, 349.4, 347.4, 391.5, 386.1, 353.0, 348.9, 345.3, 388.6, 385.1, 352.2, 347.0, 346.1, 388.5, 384.9, 350.2, 346.2, 345.4
- ne320 full (gate) / variant: median 612.366 GB/s (95.191%), µs median 1364.52, n=20, load_max=2.31, provisional=False, bytes/call=835584000
  reps: 597.0, 618.5, 619.5, 588.9, 573.2, 612.2, 618.9, 618.8, 588.6, 572.7, 612.6, 618.1, 618.5, 587.0, 572.2, 612.6, 618.4, 619.2, 588.4, 572.0
- ne320 GU-only / baseline: median 397.847 GB/s (61.845%), µs median 1400.18, n=20, load_max=2.34, provisional=False, bytes/call=557056000
  reps: 398.1, 398.7, 398.3, 398.7, 397.6, 400.5, 397.7, 397.9, 398.7, 397.8, 396.1, 397.3, 397.9, 404.2, 396.7, 396.5, 397.7, 397.4, 397.7, 398.1
- ne320 GU-only / variant: median 567.605 GB/s (88.233%), µs median 981.42, n=20, load_max=2.31, provisional=False, bytes/call=557056000
  reps: 570.4, 568.9, 566.7, 566.9, 569.3, 570.0, 567.4, 567.8, 566.4, 567.8, 569.5, 568.3, 565.6, 565.6, 566.9, 570.8, 566.8, 567.0, 566.6, 568.3
- ne320 down-only / baseline: median 268.515 GB/s (41.740%), µs median 1037.30, n=20, load_max=2.34, provisional=False, bytes/call=278528000
  reps: 274.3, 272.0, 271.5, 271.7, 266.8, 274.1, 265.8, 271.6, 265.9, 269.4, 270.4, 266.3, 265.7, 263.4, 273.8, 264.3, 267.6, 266.8, 271.2, 262.8
- ne320 down-only / variant: median 573.043 GB/s (89.079%), µs median 486.05, n=20, load_max=2.31, provisional=False, bytes/call=278528000
  reps: 567.3, 571.1, 573.8, 574.3, 575.5, 567.1, 571.7, 573.0, 574.0, 574.6, 567.8, 572.7, 572.8, 574.2, 573.5, 568.3, 571.7, 573.1, 574.0, 574.8
- ne8 full (prod) / baseline: median 327.438 GB/s (50.900%), µs median 63.80, n=20, load_max=2.34, provisional=False, bytes/call=20889600
  reps: 328.0, 328.8, 327.5, 327.3, 328.0, 327.9, 328.6, 328.7, 327.8, 327.5, 327.0, 327.8, 327.4, 327.0, 327.3, 327.2, 327.2, 326.8, 327.1, 327.1
- ne8 full (prod) / variant: median 408.492 GB/s (63.499%), µs median 51.14, n=20, load_max=2.31, provisional=False, bytes/call=20889600
  reps: 404.3, 410.4, 408.6, 408.5, 409.0, 404.5, 410.0, 408.5, 408.3, 408.3, 404.1, 409.4, 408.7, 408.2, 408.0, 404.1, 409.9, 408.7, 408.6, 408.3
- ne8 GU-only / baseline: median 417.677 GB/s (64.927%), µs median 33.34, n=20, load_max=2.34, provisional=False, bytes/call=13926400
  reps: 422.4, 417.7, 417.4, 417.8, 417.7, 422.3, 418.5, 418.4, 418.6, 418.3, 422.1, 417.2, 416.3, 417.2, 417.6, 421.5, 417.4, 416.0, 416.5, 416.7
- ne8 GU-only / variant: median 443.010 GB/s (68.865%), µs median 31.44, n=20, load_max=2.31, provisional=False, bytes/call=13926400
  reps: 447.2, 442.6, 442.9, 443.0, 442.9, 446.4, 443.1, 442.7, 443.0, 442.9, 446.3, 442.2, 442.7, 443.4, 442.5, 446.8, 443.1, 443.0, 442.8, 443.1
- ne8 down-only / baseline: median 248.433 GB/s (38.618%), µs median 28.03, n=20, load_max=2.34, provisional=False, bytes/call=6963200
  reps: 246.4, 249.1, 249.1, 248.6, 248.6, 246.0, 249.3, 249.1, 248.4, 248.9, 245.2, 248.7, 248.6, 247.9, 248.3, 244.9, 248.5, 248.4, 247.7, 247.8
- ne8 down-only / variant: median 407.054 GB/s (63.276%), µs median 17.11, n=20, load_max=2.31, provisional=False, bytes/call=6963200
  reps: 400.0, 405.4, 407.0, 408.5, 408.3, 400.4, 406.0, 407.5, 407.6, 407.6, 400.5, 405.3, 407.6, 407.7, 407.1, 400.2, 405.3, 406.8, 407.8, 407.4

- baseline positive control: median 638.136 GB/s, reps: 638.1, 638.1, 638.1, 640.8, 637.9, 638.1, 640.3, 640.1, 638.1, 638.1, 638.1, 638.2
- variant positive control: median 638.014 GB/s, reps: 643.3, 638.1, 637.9, 640.1, 638.2, 638.1, 637.7, 637.6, 637.7, 638.0, 638.0, 638.3
