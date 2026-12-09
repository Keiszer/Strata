# w6nl pilot fitter (offline pipeline)

Strata-side offline pipeline for the `w6nl64a8h`-class codebook-expert pilot:
type id **150**, gate/up of pilot layers {8,12,16,20,24,28,32,36} re-expressed
at 6.125 bpw (6-bit codes into an E4M3-exact 64-level ladder, one E4M3 scale
per row per group-of-64, FWHT128 rotation, GPTQ). Down projections and all
non-pilot layers stay byte-identical production blobs. Engine-side support
(type registration, kernels, layout-v6 parser) is a sibling slice; the frozen
format contract both sides implement is in `w6nl_common.py`'s header and
`RUNBOOK.md`.

**Placement:** `terminal/tools/w6nl/`, mirroring `terminal/tools/trellis/`
(the tree's precedent for an experimental format's encoder tooling:
`blockldl.py`, `tqenc.py`, corpus/dump drivers). `iq_pack.py` remains the
front-door packer for GGUF-native packs; this directory is pilot-only
tooling that *consumes* a production pack and emits a new one. Scripts
import `strata_quants`/`gguf_reader` from the parent tools dir (same pattern
as trellis/).

| file | job |
|---|---|
| `w6nl_common.py` | E4M3, FWHT128 (unnormalized), code pack LSB-first, rule=search scales as stored, ladder IO, minimal safetensors reader |
| `reconstruct_bf16_unbound.py` | stock Qwen BF16 + Unbound LoRA chain (fp32, JP permutations on deltas) → BF16 Unbound + verification vs UD-Q6_K_XL |
| `grams_convert.py` | STRATA_ACT_DUMP bins → rotated-domain Grams + coverage audit |
| `fit_w6nl.py` | ladder refit (Lloyd + E4M3 DP) + GPTQ static-group fit → w6 blocks + metrics |
| `gate0_check.py` | Gate 0 held-out error-energy vs incumbent (≤1.0× total, ≤1.5× band) |
| `pack_w6nl_pilot.py` | assemble pilot pack (experts.bin + native_experts.txt v6 + ladder), resumable, self-verifying |
| `reconstruct_schema.json` | bazzite drop-in schema transcribed from `gguf_merge_unbound.py` (HF key map, q4lora alpha/r, 76 fb_s1 bakes, stage tags); `.example.json` documents the format |
| `test_w6nl_smoke.py` | tiny synthetic CPU tests (no GPU/model needed) |
| `RUNBOOK.md` | exact bazzite command sequence, budgets, coordinator questions |

License/attribution: the ladder-fitting procedure adapts Radiance's
`tools/fit_w6nl.py` (StillDeadcode/radiance, Apache-2.0) per
`~/Documents/codebook-radiance.md` §1.2/§4; reimplemented in
`fit_w6nl.py` against that specification (see `w6nl_common.py` header).
JP permutation semantics ported from in-tree `qwen4_strata_to_gguf.py`.

Deviations/assumptions flagged for the coordinator (detail in RUNBOOK.md):
native_experts v6 uses NVFP4-precedent 5-column experts.bin-only lines
(--with-gguf-offsets contingency; the in-tree engine parser accepts both
shapes, and its w6nl.hpp byte contract matches w6nl_common.py exactly); Grams are pooled-only at this engine
revision (own-Gram audit reports 0% by construction); ladder
held-out split is by expert, Gate-0 bands are over the pilot sequence;
adapter semantics are transcribed from the merge script
(reconstruct_schema.json; HF-keyed lookup, q4lora alpha/r, JP-on-delta,
unscaled lm_head, fb_s1 bake).
