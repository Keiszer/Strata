# Baseline ledger — measure everything future against THIS

Established 2026-12-10/11. Every future A/B must take the **post-change** numbers below as its
control arm. Comparing a new idea against the pre-change numbers will double-count this round's win
and has already produced one inflated headline today (`opt-2`'s +18–25% was partly measured against
a baseline that lacked an arch default production already sets).

## The improvement to keep: MXFP4-39 decode, production shape

| Shape | before | after | delta | % of 643.3 |
|---|---:|---:|---:|---:|
| **Production per-layer, ne=8 (this is the number that matters)** | 332.0 GB/s | **408.5 GB/s** | **+23.1%** | 63.5% |
| Census chunk call, ne=320 | 352.6 GB/s | 612.4 GB/s | +73.7% | 95.2% |
| gate/up only (ne=320) | 402.7 | 567.6 | — | 88.2% |
| down only (ne=320) | 275.5 | 573.0 | — | 89.1% |

**The ~23% is the production-relevant win** (decode runs ne=8 per layer; ne=320 is a census-chunk
figure). Source of the win, measured separately and then stacked:
- H2: 1-`__byte_perm` + SWAR-sign E2M1 lookup replacing 12 `__byte_perm` per 32 weights — **+35.8%**
  (native FP4 conversion is absent on gfx1201, gfx950-only, so this is the ceiling-preserving path).
- H3: down-kernel `sub8` path — **+66.6%** on down; GU `sub16` neutral.
- H1 (vectorised block loads) **failed honestly**: −0.4%, SASS-identical, compiler already merges
  the byte loads into B64.

Provenance: `strata-plans/opt-1-mxfp4.md`, worktree `strata-plans/opt-1-work`, ABBA `B,V,V,B`×2,
20 reps/arm, controls ~638 GB/s both arms, max load 3.30 (nothing provisional), bitwise oracle
parity across arms. **Status: measured in a branch, not yet adopted into the live tree, pending
`review-opt-1-mxfp4.md`.**

## Other production-effective deltas from this round (same rule applies)

| Format | production-effective | status |
|---|---|---|
| BF16 indexer / router, F32 router | **≈ +2–3%** only — the headline +18–25% was measured against an archive lacking `STRATA_SMALL_UNR=3`, which production already sets (`src/core/arch_defaults.cpp:58`) | pending `rev-2` confirmation |
| BF16 PLE | batch 87.13 → **42.10 µs/token** via `pool 16→64`; T=1 exposure ≈ 0 (already overlapped) | reviewer-adopted; sector change deferred (EOF bug) |
| Q8_0 | unchanged, 95.4% / ≈100% | above bar, no work attempted |

## Rules for the next change

1. **Control arm = the post-change numbers above**, not the pre-change ones. Re-measure the control
   in the same session as the new arm (never across sessions, never across builds).
2. **Confirm the arm is production-effective before quoting a delta.** `opt-2`'s lesson: check
   `arch_defaults.cpp` and the wrapper/config env for defaults that already enable the "optimisation"
   under test — otherwise the delta collapses from 18–25% to 2–3%.
3. **Name the shape with every number.** ne=8 ≠ ne=320 ≠ prefetched chunk; a 95.2% at one shape and
   63.5% at another are both true and must never be quoted interchangeably.
4. **A residual under the 80% bar is not closed by a big number elsewhere.** MXFP4-39 still sits at
   63.5% at the production shape even after +23.1%; if that is to be pursued, it is a new experiment
   against 408.5 GB/s, not against 332.0.
