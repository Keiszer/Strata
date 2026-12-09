# w6nl pilot — bazzite runbook (offline fitter)

Coordinator executes everything here on bazzite (RX 9070 XT). **All artifacts live
under `/run/media/system/BigDrive/Strata/work-w6nl/`** — nothing heavy in `/tmp`
or `$HOME`. Tooling lives in the repo at `terminal/tools/w6nl/` (branch
`opt/w6nl-fitter`); run the scripts from the repo checkout, outputs to BigDrive.

```bash
BIG=/run/media/system/BigDrive/Strata
W=$BIG/work-w6nl
mkdir -p $W/{bf16-base,bf16-unbound,grams-cal,grams-holdout,blocks,pack-pilot} $W/dump-cal $W/dump-holdout $W/corpus
cd ~/Documents/GitHub/strata-pr7927-up   # the opt/w6nl-fitter checkout
```

## 0. Preflight

```bash
df -h $BIG                      # need >= ~200 GB free (see budget below)
python3 -c "import numpy; print(numpy.__version__)"
python3 terminal/tools/w6nl/test_w6nl_smoke.py        # 11/11 on a clean checkout
python3 -c "import huggingface_hub"                    # only for step 1 download
```

Disk budget (new data, BigDrive):

| artifact | size |
|---|---|
| `bf16-base` (Qwen/Qwen4-35B-A3B BF16 download) | ~70 GB |
| `bf16-unbound` (reconstruction output) | ~70 GB |
| Grams dumps (pooled COV, pilot layers; ×40 layers if dumped) | 0.3–1.3 GB per split |
| fitted blocks (8 layers) | ~3.3 GB |
| `pack-pilot/experts.bin` | ~26.2 GB (32 prod layers 21.1 GB + 8 pilot layers 5.05 GB; assumes prod down = Q6_K — the pack writer reads the actual prod types) |
| pilot pack other files | hardlinks to prod pack (same filesystem) ≈ 0 |

## 1. BF16 base (substrate only)

```bash
hf download Qwen/Qwen4-35B-A3B --local-dir $W/bf16-base \
    --include "*.safetensors" --include "*.json"    # ~70 GB, resumable
python3 terminal/tools/w6nl/reconstruct_bf16_unbound.py \
    --hf-dir $W/bf16-base --check-only
```

(`--download` in the script does the same via `snapshot_download` if you prefer.)

## 2. Adapter inventory → schema (needs coordinator input — see Questions)

```bash
python3 terminal/tools/w6nl/reconstruct_bf16_unbound.py --inventory \
    --adapters-dir $BIG/work-unbound-lora/adapters \
    --inventory-out $W/adapter_inventory.json
```

Transcribe `gguf_merge_unbound.py` into `$W/reconstruct_schema.json`
(start from `reconstruct_schema.example.json` beside the script): adapter
key patterns, alpha/scale convention, bake edits + order, delta tensor
forms. The script refuses to merge without the schema. **Do not guess these.**

## 3. Reconstruct BF16 Unbound + verify

```bash
python3 terminal/tools/w6nl/reconstruct_bf16_unbound.py \
    --hf-dir $W/bf16-base --adapters-dir $BIG/work-unbound-lora/adapters \
    --schema $W/reconstruct_schema.json \
    --ud-gguf $BIG/<UD-Q6_K_XL-Unbound shard1>.gguf \
    --out $W/bf16-unbound
# -> $W/bf16-unbound/reconstruct_verify.json (PASS/FAIL per targeted tensor,
#    untargeted tensors byte-identical to base BF16)
```

Verification semantics: targeted tensors converge to the UD-Q6_K_XL dequant
within Q6_K dequant error (default tol rel-RMS 0.10, `--tol-targeted`);
untargeted must be byte-identical BF16 copies of the base.

## 4. Corpus + Grams dumps

Corpus (exact files the coordinator must produce): quant_quality-style ids
JSONs from the in-tree corpus builder — disjoint cal/eval documents by
construction:

```bash
python3 terminal/tools/trellis/make_corpus.py \
    --tokenizer <production-pack>/tokenizer --out $W/corpus \
    --seg 512 --cal 4096 --eval 1024 \
    --code-dirs <local code checkouts> --md-dirs <local md dirs>
# cal.ids.json ~2.1M tokens, eval.ids.json ~0.52M tokens, disjoint docs
```

`make_corpus.py` mixes multilingual wiki + code files + generated agent
transcripts. For our EN/code-heavy serving mix, make sure ≥40% of cal tokens
come from `--code-dirs` (point it at real code trees, e.g. the Strata
checkout and other local repos); chat-templated rendering is whatever the
quant_quality runner applies — **calibration and holdout must go through the
same rendering** as each other.

Dump runs (production pack, CPU-pool coverage forced; COV on; pilot layers):
the engine hook is `STRATA_ACT_DUMP` / `STRATA_ACT_DUMP_COV=1` /
`STRATA_ACT_DUMP_LAYERS=8,12,16,20,24,28,32,36`
(`engine/src/kernels/cpu/native_expert.cpp`, ActDump). Run it through your
normal quant_quality runner invocation (the `run_parts.py --dump-dir`
pattern sets exactly this env per part), once per split:

```bash
STRATA_ACT_DUMP=$W/dump-cal/act STRATA_ACT_DUMP_COV=1 \
STRATA_ACT_DUMP_LAYERS=8,12,16,20,24,28,32,36 \
<your serve/quant_quality runner over $W/corpus/cal.ids.json, prod pack, pool coverage forced>
# repeat with dump-holdout + eval.ids.json
```

Wall-time warning: COV accumulation is O(K²) per record under a mutex
(2048² ≈ 4.2M MACs per gate/up record). At 2M tokens × 8 layers this is the
long pole — measure records/s from the first dump files (`count` field) and
size the token count accordingly; pooled gate Grams converge far earlier
(Radiance's scripted Qwen4 build used 8,192 tokens for pooled gate Grams),
and `grams_convert.py` merges multiple dump dirs, so incremental dumps
accumulate. A 128k-token smoke dump validates the whole chain in minutes;
Gate-0 numbers from small holdouts flatter GPTQ (Radiance §4.2), so grow
toward ≥2M cal / ≥500k holdout for the decision numbers. Files appear as
`act_L<l>_{gu,dn}.bin` (int64 n, int64 count, f64 Σx², f64 Σxxᵀ), pooled per
layer — there is **no per-expert dump** at this engine revision (see
Questions Q5 for the extension spec the converter already understands).

Convert (rotates Grams into the FWHT128-unnormalized fitter domain):

```bash
python3 terminal/tools/w6nl/grams_convert.py $W/dump-cal --out $W/grams-cal \
    --layers 8,12,16,20,24,28,32,36
python3 terminal/tools/w6nl/grams_convert.py $W/dump-holdout --out $W/grams-holdout \
    --layers 8,12,16,20,24,28,32,36
# -> gram_L<l>_gu.npy etc. + coverage_audit.json/.md (pooled-only dumps
#    report own-Gram coverage 0% BY CONSTRUCTION - expected, see Q5)
```

## 5. Fit (ladder refit + GPTQ)

```bash
python3 terminal/tools/w6nl/fit_w6nl.py --bf16-dir $W/bf16-unbound \
    --grams-dir $W/grams-cal --out $W/blocks \
    --ladder-out $W/w6nl_ladder.bin --resume
# -> $W/blocks/w6_blocks_L<l>.bin, metrics_L<l>.json, fit_summary.json
#    ladder refit pools pilot gate/up weights (expert-disjoint held-out in
#    ladder_info.json). --resume skips finished layers.
```

Compute anchors (CPU numpy/OpenBLAS, no GPU use): ladder histogram pass reads
~34 GB of pilot gate/up BF16 + FWHT (~10–20 min NVMe-bound); per
(layer, projection) scale search + GPTQ over 131,072 rows × 2048 is
~2–6 min at 16 threads (Radiance anchor: 7.24 s CPU/16thr for one
1024×2048 tensor *including* Hessian factorisation on their path; our
batched-rows pass amortises the factor over all experts). Budget **0.5–1.5 h**
for the 8 pilot layers; `--experts 0-3 --rtn` gives a 1-minute smoke.
The 9070 XT is unused by this fitter (a GPU GPTQ is a possible later port;
the trellis GPU encoder in `terminal/tools/trellis/` is the precedent).

## 6. Gate 0 (offline acceptance, before any serving)

```bash
python3 terminal/tools/w6nl/gate0_check.py --bf16-dir $W/bf16-unbound \
    --prod-gguf $BIG/<UD-Q6_K_XL shard1>.gguf \
    --blocks-dir $W/blocks --grams-dir $W/grams-holdout --out $W/gate0
# exit 0 = pass. Accept: total candidate/incumbent error-energy <= 1.0x,
# no 4-pilot-layer band > 1.5x, no (layer,proj) > 2.0x. Report:
# $W/gate0/gate0_report.json/.md (+ top-20 candidate error experts)
```

## 7. Assemble + verify the pilot pack

```bash
python3 terminal/tools/w6nl/pack_w6nl_pilot.py --prod-pack $W/prod-pack \
    --blocks-dir $W/blocks --out $W/pack-pilot \
    --gguf-dir $BIG/<dir of UD-Q6_K_XL shards> --gguf-shard1 $BIG/<shard1>.gguf
# resumable per layer (experts.bin.tmp[.json]); writes native_experts.txt v6 LAST
python3 terminal/tools/w6nl/pack_w6nl_pilot.py ... --verify-only   # re-checks everything
```

Serve line is then the production one with `--pack $W/pack-pilot` (engine
slice owns type-150 support; this runbook does not test serving).

Rollback is free by construction: the pilot pack is additive, the
production pack/GGUF are untouched.

## Coordinator questions (blockers/confirmations, in order)

- **Q1 (reconstruction):** paste/attach `gguf_merge_unbound.py` (or answer
  from it): adapter safetensors key schema (lora_A/B naming, alpha storage),
  scale convention (`alpha/r`? folded?), bake-edit list + before/after
  deltas, stage file naming/order, expert delta sharing (shared A/B vs
  per-expert), and any tensor renames/splits the merge performs. Until
  then `reconstruct_bf16_unbound.py` runs `--inventory` only and refuses
  to apply.
- **Q2 (engine contract):** `native_experts.txt` v6 column shape — this
  writer emits the NVFP4-precedent 5 columns (`layer gu d offset blob`,
  packed in `experts.bin`). The engine slice in this tree
  (`expert_layout.cpp`) parses 5 required columns with the GGUF-offset
  columns optional, so both shapes load; `--with-gguf-offsets` remains as
  the 8-column contingency. Confirm at merge time.
- **Q3 (rotation factor):** RESOLVED in-tree — the engine slice
  (`engine/include/strata/quant/w6nl.hpp`) implements its own unnormalized
  FWHT128 for w6nl activations and explicitly refuses Hadamard folds on
  w6nl roles, matching the fitter. No √128 compensation anywhere.
- **Q4 (production pack facts):** confirm prod `native_experts.txt` is v3
  with `gu=14, down=14` for all 40 layers and geometry 2048/512/256
  (the writer reads types from the table and refuses geometry mismatches
  for type-14 layers; strata report §0 notes the Qwen4 Q6 file types
  were to be verified on bazzite).
- **Q5 (per-expert Grams, optional for slice 1):** the engine ActDump is
  pooled-only. Slice-1 gate/up fitting uses pooled Grams (Radiance's
  production choice for gate_up). For own-Gram gate/up fitting and a real
  ≥95%-own coverage audit, the engine needs the contained extension:
  key `ActDump::acc` by `(layer, kind, expert)` and record per routed
  expert in the pool jobs (down site knows its expert; gate/up site needs
  the job's expert list) writing `<prefix>_L<l>_{gu,dn}_e<e>.bin` in the
  same binary format. `grams_convert.py` + `fit_w6nl.py`
  (`--per-expert-counts`, ≥4096-row own-Gram selection) already consume
  exactly that naming; nothing else changes.
- **Q6 (corpus runner):** confirm the exact quant_quality runner command
  on bazzite to wrap with the dump env vars in step 4 (run_parts.py's
  `--runner` precedent), and the pool-coverage forcing flag for this build.
