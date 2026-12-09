# w6nl codebook experts (type 150) — pack contract, slice 1

The normative description is the header comment in `include/strata/quant/w6nl.hpp`; this page is the
pack-side checklist for the fitter.  On bazzite the pilot pack lives under
`/run/media/system/BigDrive/Strata/work-w6nl/` (all artifacts — packs, dumps, profiles — stay on that
drive; nothing in `/tmp` or `$HOME`).

## Files in the pack directory

| file | contents |
|---|---|
| `native_experts.txt` | **v6** header (`# strata native experts v6: ... (n_expert N, total T)`), same columns as v3–v5. Layers with w6nl gate/up carry gu_type **150**; pilot down stays Q6_K (14). |
| `experts.bin` | Per layer, per expert: `[gate rows \| up rows \| down rows]` in the row layout below. Non-w6nl layers keep their GGUF slices. |
| `w6nl_ladder.bin` | Exactly **256 bytes**: 64 little-endian f32, the codebook levels for codes 0..63 (bit 5 sign, bits 0–4 magnitude). Read at load; a w6nl pack without it is refused. |
| `hadamard.txt` | **Absent** for pure w6nl packs (v6 needs none). Present only if non-w6nl layers are Hadamard-folded; a fold on a w6nl role is refused. |

## Row layout (per output row, rows sequential)

```
[packed u6 codes: 6K/8 bytes, LSB-first — code k at bits 6k..6k+5]
[E4M3 scale bytes: K/64 bytes — byte k/64 scales the group of 64 starting at k=64*(k/64)]
```

Decoded rotated-domain weight: `TABLE[code] * E4M3(scale_byte) * 2^-13`.  The `1/128` FWHT residual is
folded into the stored scales by the fitter (`q = round_E4M3(s * 2^6)`); the engine applies no extra factor.

Row bytes: `6K/8 + K/64` (K=2048 → 1568; K=2560 → 1960; K=512 → 400; K=640 → 490).

## Rotation / activations (engine side, for reference)

Activations entering a w6nl projection are rotated per 128-block by the **unnormalized** FWHT128
(butterfly widths 1,2,…,64, no signs — not Strata's `hadamard.txt` facility, which scales by `1/sqrt(128)`),
then E4M3-quantized per 128-block (`scale = amax/448`, round-to-nearest-even, clamp ±448).  This happens
inside the w6 activation quantizers on every path (GPU decode/prefill-staged, CPU pool, prompt FP16 path).
Weights must therefore be fitted/stored in exactly that rotated basis.

## Engine switches

- Build: `STRATA_W6NL_EXPERTS=ON` (default; orthogonal to `STRATA_Q6K_EXPERTS` — the pilot pack needs both).
- Pilot scope: gate/up w6nl on layers {8,12,16,20,24,28,32,36} only; down stays type 14 (Q6_K).
  Mixed types per layer are handled by the existing per-layer `NativeFmt` — no special-casing.
- Prefill takes the FP16 dequant fallback for w6nl layers (correct, slower); decode uses the generic
  grouped kernel.  A fused prefill row is slice 2.

## Verification (coordinator, bazzite)

At the pilot geometry (Qwen4-35B-A3B: n_embd 2048, expert FF 512 — the binary's 2560/640 defaults
are Flash-Next's; w6nl pairs must run at 2048/512):

```
Q4KQ_PARITY_EMBD=2048 Q4KQ_PARITY_FF=512 native_expert_parity --synthetic w6nl/q6_K w6nl/q8_0 w6nl/w6nl
# or via ctest (registered with the env already set):
ctest -R 'native_expert_parity_w6nl|native_expert_parity_refuses_w6nl|expert_layout_test' --output-on-failure
expert_layout_test <tests/data/native_experts>   # section 4 is build-geometry-agnostic; sections 1-3 need a 2560/640-geometry build
```
Expected: all kernel-level asserts strict (gpu acts bitwise, dot_ref, width invariance, decode-once,
dequantizers); the float-reference summary legs sit ~4e-2 (E4M3 activation error on synthetic random data,
cpu-gpu ~1e-7) under the 6e-2 per-150 bound. Plus the production A/B (decode tok/s, pool ms, prompt tok/s,
`quant_quality` vs UD-Q6_K_XL).

Multi-GPU note: `w6nl_ladder_upload` covers the current device only — a peer/remote card running w6nl
kernels needs its own upload while it is current (slice 1 is single-GPU; see iq_kernels.cu).
