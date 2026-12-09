"""reconstruct_bf16_unbound.py - BF16 Unbound = stock Qwen BF16 base + the
Unbound LoRA delta chain applied in fp32 (coordinator directive; NOT
Unsloth weights, NOT stock Qwen as final).

Semantics (verified 2026-12-09 from gguf_merge_unbound.py + q4lib.py +
adapter metadata on bazzite; transcribed into reconstruct_schema.json):

    bake edits (s1 basis projection, L=10..28 x 4 GGUF kinds) BEFORE
    deltas, then the summed LoRA deltas (stages 01-06,08,09 in filename
    order, alpha/r from each file's q4lora metadata; lm_head unscaled)
    applied in fp32 in GGUF tensor space, with the qwen4exp JP head
    permutations applied to the DELTAS (perm_qkv/perm_z/perm_out)
    before W += d.

This script replays that merge starting from the HF BF16 base
(Qwen/Qwen4-35B-A3B, substrate only) instead of the dequantised GGUF, so
untargeted tensors keep their exact BF16 values and targeted tensors are
the fp32 merge rounded once to BF16 - the input the w6nl fitter needs.
Work happens in GGUF tensor space (where the adapters were applied:
HF->GGUF JP permutations and the 1+w norm bakes are ported from
terminal/tools/qwen4_strata_to_gguf.py, which encodes the same layout
conversions), deltas are applied per stage in filename order, and the
result is permuted back to HF layout/names for output.

Adapter semantics (key schema, alpha/r source, bake list + order, expert
delta sharing) were transcribed from the bazzite merge script into
reconstruct_schema.json (see the transcribing commit).  Apply mode still
REFUSES to run without a schema; --inventory dumps the adapter tensors
(+ q4lora alpha/r per stage) and plans GGUF targets from them, so a
schema can be re-derived from evidence.  Remaining coordinator questions
are listed in RUNBOOK.md.

Modes:
    --check-only                 verify the HF BF16 base is complete
    --download                   fetch Qwen/Qwen4-35B-A3B (needs huggingface_hub)
    --inventory                  dump adapter inventory JSON (+ plan if --schema given)
    (default)                    reconstruct -> --out BF16 safetensors dir, then verify
    --verify-only                verify an already-written --out dir

    python3 reconstruct_bf16_unbound.py --inventory --adapters-dir $BIG/Strata/work-unbound-lora/adapters \
        --inventory-out work-w6nl/adapter_inventory.json
    python3 reconstruct_bf16_unbound.py --hf-dir work-w6nl/bf16-base \
        --adapters-dir ... --schema reconstruct_schema.json \
        --ud-gguf <UD-Q6_K_XL shard1> --out work-w6nl/bf16-unbound
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TOOLS))
import w6nl_common as C  # noqa: E402

HEADS = 32
JP = np.array([2 * (p % 16) + p // 16 for p in range(HEADS)])       # GGUF head p holds HF head JP[p]
INVJP = np.empty_like(JP)
INVJP[JP] = np.arange(HEADS)


# --------------------------------------------------------- JP transforms ---
def _perm_rows(x, perm, head_rows):
    shp = x.shape
    if shp[0] != HEADS * head_rows:
        raise ValueError("permute rows: %d rows != %d heads x %d" % (shp[0], HEADS, head_rows))
    return x.reshape(HEADS, head_rows, *shp[1:])[perm].reshape(shp)


def hf_to_gguf(x, kind):
    x = np.asarray(x, dtype=np.float32)
    if kind == "plain":
        return x.copy()
    if kind == "norm1p":
        return x + 1.0
    if kind == "jp_rows32":
        return x[JP].copy()
    if kind == "jp_rows_all":            # in_proj_z: [32*128, K]
        return _perm_rows(x, JP, x.shape[0] // HEADS)
    if kind == "jp_rows_value":          # qkv/conv1d: first half plain, value half permuted
        h = x.shape[0] // 2
        return np.concatenate([x[:h], _perm_rows(x[h:], JP, (x.shape[0] - h) // HEADS)], axis=0)
    if kind == "jp_cols_heads":          # out_proj: [N, 32*head_dim]
        shp = x.shape
        return x.reshape(shp[0], HEADS, shp[1] // HEADS, *shp[2:])[:, JP].reshape(shp).copy()
    if kind == "ssm_a":
        return (-np.exp(x.astype(np.float64))).astype(np.float32)[JP]
    raise ValueError(kind)


def gguf_vals_to_hf(x, kind):
    x = np.asarray(x, dtype=np.float32)
    if kind == "plain":
        return x.copy()
    if kind == "norm1p":
        return x - 1.0
    if kind == "jp_rows32":
        return x[INVJP].copy()
    if kind == "jp_rows_all":
        return _perm_rows(x, INVJP, x.shape[0] // HEADS)
    if kind == "jp_rows_value":
        h = x.shape[0] // 2
        return np.concatenate([x[:h], _perm_rows(x[h:], INVJP, (x.shape[0] - h) // HEADS)], axis=0)
    if kind == "jp_cols_heads":
        shp = x.shape
        return x.reshape(shp[0], HEADS, shp[1] // HEADS, *shp[2:])[:, INVJP].reshape(shp).copy()
    if kind == "ssm_a":
        y = x[INVJP].astype(np.float64)
        if np.any(y >= 0):
            raise ValueError("ssm_a: GGUF-space values must be < 0 to invert -exp (got max %.4g)" % y.max())
        return np.log(-y).astype(np.float32)
    raise ValueError(kind)


# ------------------------------------------------------------ name mapping -
LM = "model.language_model."


def gguf_to_hf(name: str):
    """GGUF tensor name -> (hf_name, kind, slice) where slice is None (whole
    tensor) or ('expert_gate'|'expert_up'|'rows', ...) describing which part
    of the HF tensor this GGUF tensor is.  Ported from
    qwen4_strata_to_gguf.py's inverse mapping (see its mat()/put_* calls);
    unknown names raise - the coordinator's targeted list must not be
    guessed at."""
    if name == "token_embd.weight":
        return LM + "embed_tokens.weight", "plain", None
    if name == "output.weight":
        return "lm_head.weight", "plain", None
    if name == "output_hc_norm.weight":
        return LM + "hyper_connection_mixer.hc_norm.weight", "norm1p", None
    if name == "output_hc_down.weight":
        return LM + "hyper_connection_mixer.input_mix_weight_down.weight", "plain", None
    if name == "output_hc_up.weight":
        return LM + "hyper_connection_mixer.input_mix_weight_up.weight", "plain", None
    m = re.match(r"blk\.(\d+)\.(.*)$", name)
    if not m:
        raise ValueError("no HF mapping known for %s" % name)
    L, rest = int(m.group(1)), m.group(2)
    B = LM + "layers.%d." % L
    table = {
        "ffn_gate_inp.weight": (B + "mlp.gate.weight", "plain", None),
        "ffn_gate_inp_shexp.weight": (B + "mlp.shared_expert_gate.weight", "plain", None),
        "ffn_gate_shexp.weight": (B + "mlp.shared_expert.gate_proj.weight", "plain", None),
        "ffn_up_shexp.weight": (B + "mlp.shared_expert.up_proj.weight", "plain", None),
        "ffn_down_shexp.weight": (B + "mlp.shared_expert.down_proj.weight", "plain", None),
        "ffn_gate_exps.weight": (B + "mlp.experts.gate_proj", "plain", "expert_gate"),
        "ffn_up_exps.weight": (B + "mlp.experts.up_proj", "plain", "expert_up"),
        "ffn_down_exps.weight": (B + "mlp.experts.down_proj", "plain", "expert_down"),
        "attn_qkv.weight": (B + "linear_attn.in_proj_qkv.weight", "jp_rows_value", None),
        "attn_gate.weight": (B + "linear_attn.in_proj_z.weight", "jp_rows_all", None),
        "ssm_out.weight": (B + "linear_attn.out_proj.weight", "jp_cols_heads", None),
        "ssm_alpha.weight": (B + "linear_attn.in_proj_a.weight", "jp_rows32", None),
        "ssm_beta.weight": (B + "linear_attn.in_proj_b.weight", "jp_rows32", None),
        "ssm_a": (B + "linear_attn.A_log", "ssm_a", None),
        "ssm_dt.bias": (B + "linear_attn.dt_bias", "jp_rows32", None),
        "ssm_conv1d.weight": (B + "linear_attn.conv1d.weight", "jp_rows_value", None),
        "ssm_norm.weight": (B + "linear_attn.norm.weight", "plain", None),
        "attn_q.weight": (B + "self_attn.q_proj.weight", "plain", None),
        "attn_k.weight": (B + "self_attn.k_proj.weight", "plain", None),
        "attn_v.weight": (B + "self_attn.v_proj.weight", "plain", None),
        "attn_output.weight": (B + "self_attn.o_proj.weight", "plain", None),
        "attn_q_norm.weight": (B + "self_attn.q_norm.weight", "norm1p", None),
        "attn_k_norm.weight": (B + "self_attn.k_norm.weight", "norm1p", None),
        "indexer.q_proj.weight": (B + "self_attn.indexer.index_qk_proj.weight", "plain", ("rows", 0)),
        "indexer.k_proj.weight": (B + "self_attn.indexer.index_qk_proj.weight", "plain", ("rows", 2)),
        "indexer.q_norm.weight": (B + "self_attn.indexer.q_layernorm.weight", "norm1p", None),
        "indexer.k_norm.weight": (B + "self_attn.indexer.k_layernorm.weight", "norm1p", None),
        "hc_attn_norm.weight": (B + "attn_hyper_connection.hc_norm.weight", "norm1p", None),
        "hc_attn_down.weight": (B + "attn_hyper_connection.input_mix_weight_down.weight", "plain", None),
        "hc_attn_up.weight": (B + "attn_hyper_connection.input_mix_weight_up.weight", "plain", None),
        "hc_attn_inject.weight": (B + "attn_hyper_connection.block_inject_weight.weight", "plain", None),
        "hc_ffn_norm.weight": (B + "mlp_hyper_connection.hc_norm.weight", "norm1p", None),
        "hc_ffn_down.weight": (B + "mlp_hyper_connection.input_mix_weight_down.weight", "plain", None),
        "hc_ffn_up.weight": (B + "mlp_hyper_connection.input_mix_weight_up.weight", "plain", None),
        "hc_ffn_inject.weight": (B + "mlp_hyper_connection.block_inject_weight.weight", "plain", None),
        "ple_key.weight": (B + "ple.key_proj.weight", "plain", None),
        "ple_value.weight": (B + "ple.value_proj.weight", "plain", None),
        "ple_conv1d.weight": (B + "ple.conv1d.weight", "plain", None),
        "ple_norm_key.weight": (B + "ple.norm_key.weight", "norm1p", None),
        "ple_norm_query.weight": (B + "ple.norm_query.weight", "norm1p", None),
        "ple_norm_conv.weight": (B + "ple.norm_conv.weight", "norm1p", None),
    }
    if rest not in table:
        raise ValueError("no HF mapping known for %s (rest %r)" % (name, rest))
    return table[rest]


# ------------------------------------------------------------- adapters ----
def natural_key(p: pathlib.Path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def adapter_files(adapters_dir) -> list:
    fs = sorted(pathlib.Path(adapters_dir).glob("*.safetensors"), key=natural_key)
    if not fs:
        raise FileNotFoundError("%s: no *.safetensors adapter stages" % adapters_dir)
    return fs


def stage_tensors(path) -> dict:
    return C.SafetensorsFile(path).tensors


def find_key(tensors: dict, templates, gguf_name: str):
    for t in templates or []:
        k = t.replace("{name}", gguf_name)
        if k in tensors:
            return k
    return None


def _extract_adapter_bases(names, templates):
    """HF adapter bases present in `names` for one key-pattern family.

    The longest post-{name} suffix wins per key: expert keys
    ...mlp.experts.gu_A match only {name}_A (stem already ends .gu/.dn),
    while dense ...lora_A keys match both {name}.lora_A and {name}_A --
    taking _A for the latter would yield spurious ...lora bases that
    reverse-map to no GGUF tensor.  (Do NOT add {name}.gu_A templates on
    the bare mlp.experts stem: gu and dn would collide into one base.)"""
    bases = set()
    for n in names:
        best = None
        best_score = (-1, -1)
        for tmpl in templates or []:
            pre, post = tmpl.split("{name}", 1) if "{name}" in tmpl else (tmpl, "")
            if n.startswith(pre) and n.endswith(post) and len(n) >= len(pre) + len(post):
                score = (len(post), len(pre))
                if score > best_score:
                    best_score = score
                    best = n[len(pre): len(n) - len(post) if post else len(n)]
        if best is not None:
            bases.add(best)
    return bases


# ------------------------------------------- GGUF tensor -> adapter plan ---
# Verified 2026-12-09 from gguf_merge_unbound.py + q4lib.py + adapter metadata
# (coordinator Q1 answers).  Adapter LoRA keys use HF module names with prefix
#   p = "model.language_model.layers.{L}."
# while the merge (and this script's GGUF-space work) addresses GGUF tensors
#   "blk.{L}.{rest}.weight".  lora_delta() translates each GGUF tensor to its
# HF adapter base BEFORE key lookup (bug B1: the blind build looked adapter
# keys up with GGUF names, which never match).
#
# Per-GGUF-rest adapter suffix (appended to p) + slice for the fused gu case.
# Expert stems end .gu/.dn so the schema's {name}_A/B templates generate the
# real keys {pfx}.gu_A/gu_B and {pfx}.dn_A/dn_B (verified on bazzite);
# _load_lora_pair therefore loads the dn pair for down tensors, never gu.
# lm_head is special-cased (exact keys, unscaled, bug B3).  Dense GDN
# (linear_attn.in_proj_qkv / in_proj_z / out_proj) adapters follow the same
# {p}...lora_A/B pattern; the merge's "attn_qkv_gate" category is our two
# separate tensors attn_qkv.weight <- in_proj_qkv and attn_gate.weight <-
# in_proj_z (assumption: one adapter pair per HF module -- --inventory on
# bazzite shows whether both exist).
REST_TO_ADAPTER = {
    "attn_q.weight": ("self_attn.q_proj", None),
    "attn_k.weight": ("self_attn.k_proj", None),
    "attn_v.weight": ("self_attn.v_proj", None),
    "attn_output.weight": ("self_attn.o_proj", None),
    "ffn_gate_shexp.weight": ("mlp.shared_expert.gate_proj", None),
    "ffn_up_shexp.weight": ("mlp.shared_expert.up_proj", None),
    "ffn_down_shexp.weight": ("mlp.shared_expert.down_proj", None),
    "ffn_gate_exps.weight": ("mlp.experts.gu", "gate"),
    "ffn_up_exps.weight": ("mlp.experts.gu", "up"),
    "ffn_down_exps.weight": ("mlp.experts.dn", None),
    "attn_qkv.weight": ("linear_attn.in_proj_qkv", None),
    "attn_gate.weight": ("linear_attn.in_proj_z", None),
    "ssm_out.weight": ("linear_attn.out_proj", None),
}
LM_HEAD_A = "base_model.model.lm_head.lora_A"
LM_HEAD_B = "base_model.model.lm_head.lora_B"

_NOTED = set()


def _note_once(key, msg):
    if key not in _NOTED:
        _NOTED.add(key)
        print(msg)


def gguf_adapter_info(gguf_name):
    """(hf_base, slice) for a GGUF tensor's LoRA delta, or None.

    hf_base is the full HF adapter stem (layer prefix included); slice is
    None, or "gate"/"up" for the two halves of the fused experts.gu delta.
    "output.weight" (lm_head) maps to the "__lm_head__" sentinel, handled by
    the caller via LM_HEAD_A/B + style delta (exact keys, unscaled)."""
    if gguf_name == "output.weight":
        return ("__lm_head__", None)
    m = re.match(r"blk\.(\d+)\.(.*)$", gguf_name)
    if not m:
        return None
    hit = REST_TO_ADAPTER.get(m.group(2))
    if hit is None:
        return None
    suffix, sl = hit
    return ("model.language_model.layers.%s.%s" % (m.group(1), suffix), sl)


def hf_base_to_ggufs(hf_base):
    """Reverse of gguf_adapter_info, for --inventory planning: HF adapter
    stem -> [GGUF tensor name(s)].  Layer-scoped (parses layers.{L}); the
    fused gu stem maps to both gate and up GGUF tensors."""
    if hf_base in ("base_model.model.lm_head",) or hf_base.endswith(".lm_head"):
        return ["output.weight"]
    m = re.match(r"model\.language_model\.layers\.(\d+)\.(.*)$", hf_base)
    if not m:
        return []
    L, suffix = m.group(1), m.group(2)
    return sorted("blk.%s.%s" % (L, rest) for rest, (sfx, _sl) in REST_TO_ADAPTER.items()
                    if sfx == suffix)


def _stage_q4lora(st, schema):
    """(alpha, r, meta_dict) for one adapter stage.

    Bug B4: the scale source is the file's q4lora metadata JSON blob (key
    "q4lora": fields alpha, r, expert_mode, targets, merge_scale), NOT
    st.meta["lora_alpha"].  Accepts the blob as a JSON string or a dict;
    falls back to schema alpha (32.0, constant across all 8 LoRA stages)
    and schema r/r_fallback (None -> rank of A, which must then equal r)."""
    blob = st.meta.get("q4lora")
    if blob is not None:
        if isinstance(blob, str):
            try:
                d = json.loads(blob)
            except json.JSONDecodeError as e:
                raise ValueError("%s: q4lora metadata is not JSON: %s" % (st.path, e))
            if not isinstance(d, dict):
                raise ValueError("%s: q4lora metadata JSON is not an object" % st.path)
        elif isinstance(blob, dict):
            d = blob
        else:
            raise ValueError("%s: q4lora metadata has unexpected type %s" % (st.path, type(blob)))
        return (float(d.get("alpha", schema.get("alpha", 32.0))),
                (int(d["r"]) if d.get("r") is not None
                 else (int(schema["r"]) if schema.get("r") is not None
                       else (int(schema["r_fallback"]) if schema.get("r_fallback") is not None else None))),
                d)
    alpha = float(schema.get("alpha", 32.0))
    r = schema.get("r", schema.get("r_fallback"))
    return alpha, (int(r) if r is not None else None), {}


def _infer_rank(A, K, what):
    if A.ndim == 2:
        if A.shape[1] == K:
            return A.shape[0]
        if A.shape[0] == K:
            return A.shape[1]
    elif A.ndim == 3:
        if A.shape[2] == K:
            return A.shape[1]
        if A.shape[1] == K:
            return A.shape[2]
    raise ValueError("%s: cannot infer LoRA rank from A %s with K=%d" % (what, A.shape, K))


def _compose_2d(A, B, N, K, what):
    """Shared LoRA delta [N, K] from A/B, either convention."""
    if A.ndim == 2 and B.ndim == 2:
        if A.shape[1] == K and B.shape == (N, A.shape[0]):
            return np.ascontiguousarray(B @ A)
        if A.shape[0] == K and B.shape == (A.shape[1], N):
            return np.ascontiguousarray(B.T @ A.T)  # == (A @ B).T
    raise ValueError("%s: A %s B %s do not compose to [%d, %d]" % (what, A.shape, B.shape, N, K))


def _compose_3d(A, B, E, N, K, what):
    """Per-expert/shared LoRA delta [E, N, K] (expert_mode=shared_h: one side
    is shared 2D, the other may be per-expert 3D, either K/r convention)."""
    if A.ndim == 2 and B.ndim == 2:
        if A.shape[1] == K and B.shape == (N, A.shape[0]):
            return np.broadcast_to((B @ A)[None], (E, N, K)).copy()
        if A.shape[0] == K and B.shape == (A.shape[1], N):
            return np.broadcast_to((B.T @ A.T)[None], (E, N, K)).copy()
    if A.ndim == 2 and B.ndim == 3:
        if A.shape[1] == K and B.shape == (E, N, A.shape[0]):
            return np.einsum("eor,erk->eok", B, np.broadcast_to(A, (E,) + A.shape))
        if A.shape[0] == K and B.shape[2] == A.shape[1] and B.shape[:2] == (E, N):
            return np.einsum("eor,kr->eok", B, A)
    if A.ndim == 3 and B.ndim == 3:
        if A.shape == (E, A.shape[1], K) and B.shape == (E, N, A.shape[1]):
            return np.einsum("eor,erk->eok", B, A)
        if A.shape == (E, K, A.shape[2]) and B.shape == (E, N, A.shape[2]):
            return np.einsum("ekr,enr->enk", A, B)
    if A.ndim == 3 and B.ndim == 2:
        if A.shape == (E, A.shape[1], K) and B.shape == (N, A.shape[1]):
            return np.einsum("eor,erk->eok", np.broadcast_to(B, (E,) + B.shape), A)
        if A.shape == (E, K, A.shape[2]) and B.shape == (N, A.shape[2]):
            return np.einsum("enr,ekr->enk", np.broadcast_to(B, (E, N, B.shape[1])), A)
    raise ValueError("%s: A %s B %s do not compose to [%d, %d, %d] "
                     "(shared/per-expert x normal/transposed)" % (what, A.shape, B.shape, E, N, K))


def _to_gguf_space(D_hf, kind, gguf_name):
    """Permute an HF-space delta to GGUF space (bug B2).

    The merge applies perm_qkv/perm_z/perm_out to the DELTA before W += d;
    hf_to_gguf with the weight's own kind is exactly those permutations
    (identity for plain kinds).  norm1p (+1 shift) leaves additive deltas
    unchanged; ssm_a deltas are refused (nonlinear -exp space)."""
    D = np.ascontiguousarray(D_hf, dtype=np.float32)
    if kind == "norm1p":
        return D
    if kind == "ssm_a":
        raise ValueError("%s: LoRA deltas in ssm_a (-exp) space are not supported" % gguf_name)
    return hf_to_gguf(D, kind)


def _load_lora_pair(st, schema, hf_base):
    """(A, B) for one HF adapter base in one stage, or (None, None).

    {name} in the key patterns is the HF base (bug B1).  Pattern order is
    load-bearing: dense .lora_A/B is tried first; expert stems (.gu/.dn)
    resolve via {name}_A/B, so down loads dn_A/B, never the gu pair."""
    pats = schema.get("adapter_key_patterns", {})
    ak = find_key(st.tensors, pats.get("lora_a"), hf_base)
    bk = find_key(st.tensors, pats.get("lora_b"), hf_base)
    if ak is None and bk is None:
        return None, None
    if (ak is None) != (bk is None):
        raise ValueError("stage %s: adapter %s has only one of lora_A/lora_B (%s/%s)"
                         % (st.path, hf_base, ak, bk))
    return st.f32(ak), st.f32(bk)


def _lora_scale(st, schema, A, K, what, force_unscaled=False):
    """alpha/r as float32 (bug B3: force_unscaled for lm_head)."""
    if force_unscaled:
        return np.float32(1.0)
    mode = schema.get("scale_mode", "alpha_over_r")
    if mode == "one":
        s = 1.0
    elif mode == "alpha_over_r":
        alpha, r_meta, _q4 = _stage_q4lora(st, schema)
        r = r_meta if r_meta is not None else _infer_rank(A, K, what)
        s = alpha / r
    else:
        raise ValueError("unknown scale_mode %r" % mode)
    return np.float32(s * float(schema.get("merge_scale", 1.0)))


def _gu_half_delta(st, schema, hf_base, A, B, half_shape, sl, scale):
    """One gate/up half of the fused experts.gu delta (bug B1).

    The gu adapter is fused [E, 2I, H]; B's output rows decide: 2N -> slice
    the fused delta, N -> half-shaped adapter composed directly (with a
    once-only note).  Anything else raises."""
    E, N, K = half_shape
    what = "%s %s" % (hf_base, st.path)
    n_out = B.shape[0] if B.ndim == 2 else (B.shape[1] if B.ndim == 3 else None)
    if n_out == 2 * N:
        Df = (_compose_3d(A, B, E, 2 * N, K, what + " [fused]") * scale).astype(np.float32)
        part = Df[:, :N] if sl == "gate" else Df[:, N:2 * N]
        return _to_gguf_space(np.ascontiguousarray(part), "plain", hf_base)
    if n_out == N:
        _note_once(("gu-half", hf_base),
                     "%s: gu adapter is half-shaped; composing %s half directly" % (what, sl))
        D = (_compose_3d(A, B, E, N, K, what + " [half]") * scale).astype(np.float32)
        return _to_gguf_space(D, "plain", hf_base)
    raise ValueError("%s: gu B rows %s match neither fused 2N=%d nor half N=%d"
                     % (what, B.shape, 2 * N, N))


def _fused_gu_delta(st, schema, hf_base, E, N2, K):
    """Full fused experts.gu delta [E, N2, K] for the joint fused path."""
    A, B = _load_lora_pair(st, schema, hf_base)
    if A is None:
        return None
    scale = _lora_scale(st, schema, A, K, "%s %s [fused gu]" % (hf_base, st.path))
    D = _compose_3d(A, B, E, N2, K, "%s %s [fused gu]" % (hf_base, st.path))
    return _to_gguf_space((D * scale).astype(np.float32), "plain", hf_base)


def _lm_head_lora_delta(st, schema, Wshape):
    """lm_head LoRA delta, UNSCALED raw B@A (bug B3)."""
    ak = schema.get("lm_head_lora_a", LM_HEAD_A)
    bk = schema.get("lm_head_lora_b", LM_HEAD_B)
    has_a, has_b = ak in st.tensors, bk in st.tensors
    if not has_a and not has_b:
        return None
    if has_a != has_b:
        raise ValueError("stage %s has only one of lm_head lora_A/B" % st.path)
    if len(Wshape) != 2:
        raise ValueError("output.weight: base shape %s is not 2D" % (Wshape,))
    A, B = st.f32(ak), st.f32(bk)
    return _compose_2d(A, B, Wshape[0], Wshape[1],
                       "lm_head %s" % st.path).astype(np.float32)


def output_style_delta(st, schema, Wshape):
    """The lm_head_style_delta tensor (stage 10 file), added directly
    unscaled.  Searched in every stage file; only the stage 10 file has it."""
    subs = schema.get("lm_head_style_delta_substrings", ["lm_head_style_delta"])
    out = None
    for name in st.tensors:
        if any(s in name for s in subs):
            s = np.asarray(st.f32(name), dtype=np.float32)
            if s.shape != tuple(Wshape):
                raise ValueError("%s in %s: style-delta shape %s != base %s"
                                 % (name, st.path, s.shape, Wshape))
            out = s if out is None else out + s
    return out


def select_lora_stages(stage_files, schema):
    """LoRA-bearing stage files in filename order (merge sums 01-06,08,09).

    schema lora_stage_files (exact names) wins; else lora_stage_tags are
    filename substrings (default tags cover zero-padded stage01..09
    spellings -- verify with --inventory if the bazzite filenames differ).
    The style-delta search always scans ALL stage files separately."""
    if schema.get("lora_stage_files"):
        want = set(schema["lora_stage_files"])
        sel = [p for p in stage_files if p.name in want]
        missing = want - {p.name for p in sel}
        if missing:
            raise ValueError("schema lora_stage_files not on disk: %s" % sorted(missing))
        return sel
    tags = schema.get("lora_stage_tags")
    if not tags:
        _note_once(("lora-stages", "all"),
                     "warning: schema has no lora_stage_tags/files; using all %d stage files"
                     % len(stage_files))
        return list(stage_files)
    sel = [p for p in stage_files if any(t in p.name for t in tags)]
    print("LoRA stages (%d of %d files): %s" % (len(sel), len(stage_files), [p.name for p in sel]))
    return sel


def lora_delta(st: C.SafetensorsFile, schema, gguf_name, Wshape):
    """One stage's GGUF-space delta for a GGUF tensor, fp32, or None.

    Flow (verified against gguf_merge_unbound.py, bugs B1-B4):
      1. translate the GGUF name to its HF adapter base (B1);
      2. read A/B by HF names; scale alpha/r from the stage's q4lora
         metadata JSON (B4), schema alpha=32.0 fallback;
      3. compose the delta in HF space, permute it to GGUF space with the
         same hf_to_gguf kind transform as the weights, and return it, so
         the caller keeps doing Wg += d in GGUF space (B2: the merge
         permutes perm_qkv/perm_z/perm_out deltas before adding);
      4. lm_head ("output.weight") is UNSCALED raw B@A (B3; the style
         delta is added separately by output_style_delta).
    Wshape is the GGUF-space base shape ([N, K] or [E, N, K])."""
    info = gguf_adapter_info(gguf_name)
    if info is None:
        return None
    hf_base, sl = info
    if hf_base == "__lm_head__":
        return _lm_head_lora_delta(st, schema, Wshape)
    A, B = _load_lora_pair(st, schema, hf_base)
    if A is None:
        if schema.get("delta_tensors"):
            pats = schema.get("adapter_key_patterns", {})
            dk = find_key(st.tensors, pats.get("delta"), hf_base)
            if dk is not None:
                D = np.asarray(st.f32(dk), dtype=np.float32)
                if D.shape != tuple(Wshape):
                    raise ValueError("%s in %s: delta shape %s != base %s"
                                     % (dk, st.path, D.shape, Wshape))
                kind = gguf_to_hf(gguf_name)[1]
                return _to_gguf_space(D, kind, gguf_name)
        return None
    kind = gguf_to_hf(gguf_name)[1]  # fail loud on unmappable names
    if sl in ("gate", "up"):
        if len(Wshape) != 3:
            raise ValueError("%s: expert base shape %s is not 3D" % (gguf_name, Wshape))
        scale = _lora_scale(st, schema, A, Wshape[2], "%s %s" % (hf_base, st.path))
        return _gu_half_delta(st, schema, hf_base, A, B, tuple(Wshape), sl, scale)
    if len(Wshape) == 2:
        N, K = Wshape
        scale = _lora_scale(st, schema, A, K, "%s %s" % (hf_base, st.path))
        D = _compose_2d(A, B, N, K, "%s %s" % (hf_base, st.path))
    elif len(Wshape) == 3:
        E, N, K = Wshape
        scale = _lora_scale(st, schema, A, K, "%s %s" % (hf_base, st.path))
        D = _compose_3d(A, B, E, N, K, "%s %s" % (hf_base, st.path))
    else:
        raise ValueError("%s: base shape %s unsupported" % (gguf_name, Wshape))
    return _to_gguf_space((D * scale).astype(np.float32), kind, gguf_name)


_FB_BASIS_CACHE = {}


def _fb_client(schema):
    """(torch, fast_bake) lazily imported from schema bake_kit_dir (bug B5).

    The kit is the bazzite backup at
    /run/media/system/BigDrive/Strata/work-w6nl/unbound-kit-backup
    (bake/, fast_bake.py, q4lib.py); /tmp/unbound-kit may vanish on reboot."""
    kit = schema.get("bake_kit_dir")
    if not kit:
        raise ValueError("fb_s1 bake needs schema bake_kit_dir (unbound-kit-backup path)")
    if kit not in sys.path:
        sys.path.insert(0, kit)
    try:
        import torch
    except ImportError as e:
        raise SystemExit("fb_s1 bake needs torch (bazzite env): %s" % e)
    try:
        import fast_bake as FB
    except ImportError as e:
        raise SystemExit("fb_s1 bake needs fast_bake from bake_kit_dir=%s: %s" % (kit, e))
    return torch, FB


def _fb_basis(FB, kind, cls, shape, schema):
    """Bake basis, computed once per (kind, cls, shape) via FB.basis_for.

    The call is adapted to FB.basis_for's signature by inspection
    (keyword kind/cls/shape where accepted, else positional (kind, cls));
    a mismatch raises loudly naming the real signature."""
    key = (kind, cls, tuple(int(x) for x in shape))
    if key in _FB_BASIS_CACHE:
        return _FB_BASIS_CACHE[key]
    import inspect
    fn = FB.basis_for
    if not callable(fn):
        raise ValueError("fast_bake has no callable basis_for")
    try:
        names = set(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        names = set()
    kw = {}
    if "kind" in names:
        kw["kind"] = kind
    if "cls" in names:
        kw["cls"] = cls
    if "shape" in names:
        kw["shape"] = tuple(int(x) for x in shape)
    try:
        basis = fn(**kw) if kw else fn(kind, cls)
    except TypeError as e:
        if kw:
            try:
                basis = fn(kind, cls)
            except TypeError:
                raise ValueError("FB.basis_for call failed for kind=%r cls=%r (tried %r): %s"
                                 % (kind, cls, kw, e))
        else:
            raise ValueError("FB.basis_for(kind, cls) failed for (%r, %r): %s" % (kind, cls, e))
    _FB_BASIS_CACHE[key] = basis
    print("fb_s1: basis cached kind=%r cls=%r shape=%s" % (kind, cls, tuple(int(x) for x in shape)))
    return basis


def _fb_strength(entry, schema):
    """Bake strength s = strength[cls] (lsc empty, norm_preserve=false).

    Entry "s" wins; else schema s1_strength[cls]; else the kit job JSON
    (bake_job_json path, or bake/*.json under bake_kit_dir) is searched for
    a strength map.  Otherwise a loud error tells the coordinator to fill s
    from the kit (strength values live on bazzite, not in this repo)."""
    if entry.get("s") is not None:
        return float(entry["s"])
    cls = entry.get("s1_cls")
    table = schema.get("s1_strength") or {}
    if cls in table and table[cls] is not None:
        return float(table[cls])
    tried = []
    cfg = None
    if schema.get("bake_job_json"):
        try:
            cfg = json.loads(pathlib.Path(schema["bake_job_json"]).read_text())
            tried.append(schema["bake_job_json"])
        except OSError as e:
            raise ValueError("schema bake_job_json unreadable: %s" % e)
    elif schema.get("bake_kit_dir"):
        kit = pathlib.Path(schema["bake_kit_dir"])
        for pat in ("bake/*.json", "*.json"):
            for p in sorted(kit.glob(pat)):
                try:
                    d = json.loads(p.read_text())
                except (OSError, ValueError):
                    continue
                tried.append(str(p))
                if isinstance(d, dict) and isinstance(d.get("strength"), dict):
                    cfg = d
                    break
                if isinstance(d, dict) and cls in d and isinstance(d[cls], (int, float)):
                    print("fb_s1: strength %s=%s from %s" % (cls, d[cls], p))
                    return float(d[cls])
            if cfg is not None:
                break
    if isinstance(cfg, dict):
        st = cfg.get("strength")
        if isinstance(st, dict) and cls in st:
            print("fb_s1: strength %s=%s from %s" % (cls, st[cls], tried[-1] if tried else "bake_job_json"))
            return float(st[cls])
    raise ValueError("fb_s1 %s has no strength: set entry s (s = strength[%r], lsc empty) or "
                     "schema s1_strength[%r]; kit files tried: %s"
                     % (entry.get("tensor"), cls, cls, tried))


def _fb_edit_inplace(torch, FB, W, basis, s):
    """Apply FB.edit_ to fp32 numpy W via a shared torch tensor (in place
    where W is contiguous float32; otherwise on a contiguous copy that is
    returned).  The edit_ call is adapted by inspection; norm_preserve=false
    per the merge (the merge never preserves norms)."""
    import inspect
    Wc = np.ascontiguousarray(W, dtype=np.float32)
    t = torch.from_numpy(Wc)
    try:
        names = set(inspect.signature(FB.edit_).parameters)
    except (TypeError, ValueError):
        names = set()
    try:
        if "norm_preserve" in names:
            FB.edit_(t, basis, s, norm_preserve=False)
        elif "s" in names:
            FB.edit_(t, basis, s=s)
        else:
            try:
                FB.edit_(t, basis, s)
            except TypeError:
                FB.edit_(t, basis, s=s)
    except TypeError as e:
        raise ValueError("FB.edit_ call failed (basis=%r, s=%r): %s; adapt _fb_edit_inplace "
                         "to its signature" % (type(basis), s, e))
    return Wc


def apply_bake(W, edits, gguf_name, schema=None):
    for e in edits or []:
        if e.get("tensor") != gguf_name:
            continue
        op = e.get("op")
        if op == "scale":
            W = W * np.float32(e["value"])
        elif op == "add":
            W = W + np.float32(e["value"])
        elif op == "set":
            W = np.full_like(W, np.float32(e["value"]))
        elif op == "clamp_abs":
            W = np.clip(W, -e["value"], e["value"])
        elif op == "noop_note":
            pass
        elif op == "fb_s1":
            # Bug B5: torch basis-projection edit (FB.edit_), bake BEFORE
            # deltas.  Bases are precomputed once via FB.basis_for and
            # cached; torch.from_numpy shares memory with our fp32 arrays.
            if schema is None:
                raise ValueError("fb_s1 bake for %s needs the schema (bake_kit_dir)" % gguf_name)
            torch, FB = _fb_client(schema)
            basis = _fb_basis(FB, e.get("s1_kind"), e.get("s1_cls"), W.shape, schema)
            W = _fb_edit_inplace(torch, FB, W, basis, _fb_strength(e, schema))
        else:
            raise ValueError("bake edit op %r not implemented (schema %s)" % (op, gguf_name))
    return W


# ------------------------------------------------------------------ main ---
def inventory(adapters_dir, out_path=None, schema=None, hf_index=None):
    inv = {"stages": []}
    for p in adapter_files(adapters_dir):
        st = C.SafetensorsFile(p)
        tensors = {n: {"shape": t["shape"], "dtype": t["dtype"]} for n, t in sorted(st.tensors.items())}
        entry = {"file": p.name, "metadata": st.meta, "tensors": tensors}
        q4 = st.meta.get("q4lora")
        if q4 is not None:
            try:
                entry["q4lora"] = json.loads(q4) if isinstance(q4, str) else q4
            except json.JSONDecodeError:
                entry["q4lora"] = {"_unparseable": str(q4)[:200]}
        inv["stages"].append(entry)
        print("%s: %d tensors, q4lora=%s" % (p.name, len(tensors), entry.get("q4lora")))
    if schema is not None:
        pats = schema.get("adapter_key_patterns", {})
        planned = {}
        for s in inv["stages"]:
            names = set(s["tensors"])
            bases = _extract_adapter_bases(names, pats.get("lora_a", []) or [])
            for b in sorted(bases):
                has_b = find_key(names, pats.get("lora_b"), b) is not None
                tag = s["file"] + ":" + b + ("" if has_b else ":MISSING-B")
                for g in hf_base_to_ggufs(b) or ["??:" + b]:
                    planned.setdefault(g, []).append(tag)
            for sub in schema.get("lm_head_style_delta_substrings", ["lm_head_style_delta"]):
                for n in sorted(names):
                    if sub in n:
                        planned.setdefault("output.weight", []).append(s["file"] + ":" + n + " (style)")
        for e in schema.get("bake_edits", []) or []:
            if e.get("op") != "noop_note":
                planned.setdefault(e["tensor"], []).append("bake:" + str(e.get("op")))
        inv["planned_targets"] = {k: sorted(set(v)) for k, v in sorted(planned.items())}
        print("planned targeted GGUF tensors: %d" % len(inv["planned_targets"]))
        for g, stages in inv["planned_targets"].items():
            try:
                hf, kind, sl = gguf_to_hf(g)
            except ValueError as e:
                print("  !! %s: %s" % (g, e))
                continue
            print("  %-46s stages=%s -> %s (%s, %s)" % (g, len(set(x.split(":")[0] for x in stages)),
                                                          hf, kind, sl))
        sel = [p.name for p in select_lora_stages(adapter_files(adapters_dir), schema)]
        inv["lora_stage_selection"] = sel
        print("LoRA stage selection for the delta sum: %s" % sel)
    if out_path:
        pathlib.Path(out_path).write_text(json.dumps(inv, indent=1) + "\n")
        print("wrote %s" % out_path)
    return inv


def check_base(hf_dir, download=False, repo="Qwen/Qwen4-35B-A3B"):
    hf_dir = pathlib.Path(hf_dir)
    if download:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            raise SystemExit("huggingface_hub not installed; run:\n  hf download %s --local-dir %s" % (repo, hf_dir))
        snapshot_download(repo, local_dir=str(hf_dir), allow_patterns=["*.safetensors", "*.json"])
    idx_path = hf_dir / "model.safetensors.index.json"
    single = hf_dir / "model.safetensors"
    if not idx_path.is_file() and not single.is_file():
        raise SystemExit("%s: no model.safetensors.index.json or model.safetensors - BF16 base incomplete.\n"
                         "  hf download %s --local-dir %s" % (hf_dir, repo, hf_dir))
    if single.is_file() and not idx_path.is_file():
        wm = C.load_index(hf_dir)
        print("BF16 base %s: single model.safetensors, %d tensors, %.2f GiB" %
              (hf_dir, len(wm), single.stat().st_size / 2 ** 30))
        return wm
    idx = json.loads(idx_path.read_text())
    shards = sorted(set(idx["weight_map"].values()))
    missing = [s for s in shards if not (hf_dir / s).is_file()]
    total = idx.get("metadata", {}).get("total_size")
    on_disk = sum((hf_dir / s).stat().st_size for s in shards if (hf_dir / s).is_file())
    print("BF16 base %s: %d shards, %.2f GiB on disk (index total_size %s), missing: %s" %
          (hf_dir, len(shards), on_disk / 2 ** 30, ("%.2f GiB" % (total / 2 ** 30)) if total else "?", missing))
    if missing:
        raise SystemExit("missing shards, download incomplete")
    return idx["weight_map"]


class UDGGUF:
    """UD-Q6_K_XL Unbound reader for verification (strata_quants dequant)."""

    def __init__(self, shard1):
        sys.path.insert(0, str(TOOLS))
        import gguf_reader as G
        import strata_quants as Q
        self.Q = Q
        first = pathlib.Path(shard1)
        m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", first.name)
        self.paths = [first.with_name(first.name[:m.start()] + "-%05d-of-%05d.gguf" % (i, int(m.group(2))))
                      for i in range(1, int(m.group(2)) + 1)] if m else [first]
        self.files = {}
        for p in self.paths:
            g = G.GGUFFile(p)
            mm = np.memmap(p, dtype=np.uint8, mode="r")
            for t in g.tensors:
                self.files[t.name] = (g, t, mm)

    def dequant(self, name):
        g, t, mm = self.files[name]
        raw = np.ascontiguousarray(mm[g.data_start + t.offset: g.data_start + t.offset + t.expected_bytes()])
        tname = t.type_name
        if tname == "BF16":
            return C.bf16_to_f32(raw.view(np.uint16)).reshape(t.shape[::-1]).astype(np.float32), tname
        return self.Q.dequantize(raw, t.type_name).reshape(t.shape[::-1]).astype(np.float32), tname


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-dir", help="stock Qwen BF16 base (HF layout)")
    ap.add_argument("--download", action="store_true", help="snapshot_download the base into --hf-dir first")
    ap.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--adapters-dir")
    ap.add_argument("--schema", help="adapter/bake schema JSON (required to apply; see example)")
    ap.add_argument("--inventory", action="store_true")
    ap.add_argument("--inventory-out")
    ap.add_argument("--ud-gguf", help="UD-Q6_K_XL Unbound shard 1 (verification reference)")
    ap.add_argument("--out", help="reconstructed BF16 safetensors dir")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--tol-targeted", type=float, default=0.10, help="max rel-RMS vs UD dequant for targeted tensors")
    ap.add_argument("--tol-untargeted", type=float, default=0.12, help="max rel-RMS vs UD dequant for sampled untargeted")
    ap.add_argument("--verify-untargeted-sample", type=int, default=8)
    ap.add_argument("--seed", type=int, default=C.DEFAULT_SEED)
    a = ap.parse_args()

    schema = json.loads(pathlib.Path(a.schema).read_text()) if a.schema else None
    if a.inventory:
        if not a.adapters_dir:
            ap.error("--inventory needs --adapters-dir")
        inventory(a.adapters_dir, a.inventory_out, schema)
        return 0
    if not a.hf_dir:
        ap.error("--hf-dir required")
    index = check_base(a.hf_dir, a.download, a.repo) if not a.verify_only else C.load_index(a.out)
    if a.check_only:
        return 0
    if not a.verify_only and (not a.adapters_dir or schema is None):
        ap.error("apply mode needs --adapters-dir AND --schema (adapter semantics live in gguf_merge_unbound.py; "
                 "run --inventory first and transcribe them - see reconstruct_schema.example.json)")

    # targeted GGUF tensors: HF adapter bases found in the actual stages,
    # mapped back to GGUF names (bug B1), plus bake-edit tensors.
    stage_files = adapter_files(a.adapters_dir) if a.adapters_dir else []
    stage_objs = [C.SafetensorsFile(p) for p in stage_files]
    lora_stage_objs = ([s for s in stage_objs if s.path.name in
                        {p.name for p in select_lora_stages(stage_files, schema)}]
                       if schema and not a.verify_only else list(stage_objs))
    targets = []
    if schema:
        pats = schema.get("adapter_key_patterns", {})
        all_names = set()
        for st in stage_objs:
            all_names.update(st.tensors)
        hf_bases = set()
        for field in ("lora_a", "lora_b", "delta"):
            hf_bases.update(_extract_adapter_bases(all_names, pats.get(field, []) or []))
        cand = set()
        for b in sorted(hf_bases):
            gs = hf_base_to_ggufs(b)
            if not gs:
                print("note: adapter base %s maps to no GGUF tensor (no delta looked up)" % b)
            cand.update(gs)
        for e in schema.get("bake_edits", []) or []:
            if e.get("op") != "noop_note":
                cand.add(e["tensor"])
        targets = sorted(cand)
        print("targeted GGUF tensors (%d): %s" % (len(targets), targets[:12]))
        for g in targets:
            gguf_to_hf(g)   # fail loud on unmappable names before touching weights

    # group targets by HF tensor (slices share one HF tensor)
    by_hf = {}
    for g in targets:
        hf, kind, sl = gguf_to_hf(g)
        by_hf.setdefault(hf, []).append((g, kind, sl, targets.index(g)))
    # fused-expert HF tensors: separate HF names may not exist
    fused_of = {}
    for hf in list(by_hf):
        if hf in index:
            continue
        m = re.match(r"(.*)mlp\.experts\.(gate|up|down)_proj$", hf)
        if m:
            fused = m.group(1) + "mlp.experts.gate_up_proj"
            if fused in index:
                fused_of[hf] = fused
                continue
        raise SystemExit("%s: HF tensor not in the BF16 base index (and no fused gate_up_proj)" % hf)
    eff_by_hf = {}
    for hf, lst in by_hf.items():
        eff_by_hf.setdefault(fused_of.get(hf, hf), []).extend(lst)

    ud = UDGGUF(a.ud_gguf) if a.ud_gguf else None
    verify_rows = []

    def _is_fused_gu(hf_name, entries):
        if not hf_name.endswith("mlp.experts.gate_up_proj"):
            return False
        return sorted(sl for (_g, _k, sl, _i) in entries) == ["expert_gate", "expert_up"]

    def _process_fused_gu(hf_name, entries, out_arr):
        """Joint fused experts.gu path: both GGUF halves share one adapter
        and one fused delta; applying it per half would double-count."""
        E, N2, K = out_arr.shape
        if N2 % 2:
            raise ValueError("%s: fused rows %d not even" % (hf_name, N2))
        by_role = {"gate" if sl == "expert_gate" else "up": g for (g, _k, sl, _i) in entries}
        hf_base = hf_name[: -len("gate_up_proj")] + "gu"
        Wg = np.ascontiguousarray(out_arr, dtype=np.float32)  # plain kind
        if not a.verify_only:
            if schema.get("bake_when", "before_deltas") == "before_deltas":
                for g in by_role.values():
                    Wg = apply_bake(Wg, schema.get("bake_edits"), g, schema)
            for stg in lora_stage_objs:
                Df = _fused_gu_delta(stg, schema, hf_base, E, N2, K)
                if Df is not None:
                    Wg = Wg + Df
            if schema.get("bake_when", "before_deltas") != "before_deltas":
                for g in by_role.values():
                    Wg = apply_bake(Wg, schema.get("bake_edits"), g, schema)
        if ud is not None:
            for role, (g, part) in (("gate", (by_role["gate"], Wg[:, :N2 // 2])),
                                    ("up", (by_role["up"], Wg[:, N2 // 2:]))):
                ref, tname = ud.dequant(g)
                if ref.shape != part.shape:
                    raise ValueError("%s: UD GGUF shape %s != reconstructed GGUF-space %s"
                                     % (g, ref.shape, part.shape))
                rel = float(np.sqrt(np.mean((part - ref) ** 2))
                            / max(np.sqrt(np.mean(ref.astype(np.float64) ** 2)), 1e-30))
                verify_rows.append({"tensor": g, "kind": "targeted", "gguf_type": tname,
                                    "rel_rms_vs_ud": rel, "tol": a.tol_targeted, "pass": rel <= a.tol_targeted})
                print("verify %-44s relRMS %.4f (tol %.3f) %s"
                      % (g, rel, a.tol_targeted, "ok" if rel <= a.tol_targeted else "FAIL"))
        return Wg.astype(np.float32)

    def process_hf_tensor(hf_name):
        """Reconstructed fp32 HF tensor (only targeted ones are called)."""
        shard = index[hf_name]
        st = C.SafetensorsFile(pathlib.Path(a.hf_dir) / shard) if not a.verify_only else \
            C.SafetensorsFile(pathlib.Path(a.out) / shard)
        base = st.f32(hf_name)
        out_arr = base.copy()
        if _is_fused_gu(hf_name, eff_by_hf[hf_name]):
            return _process_fused_gu(hf_name, eff_by_hf[hf_name], out_arr)
        for (g, kind, sl, _i) in eff_by_hf[hf_name]:
            # extract this GGUF tensor's HF-space slice
            if sl in ("expert_gate", "expert_up", "expert_down"):
                role = sl.split("_")[1]
                if hf_name.endswith("gate_up_proj"):
                    E, N2, K = base.shape
                    part = {"gate": out_arr[:, :N2 // 2], "up": out_arr[:, N2 // 2:],
                            "down": out_arr}[role] if role != "down" else out_arr
                    hf_part = part.copy()
                    sl_kind = "fused_half"
                else:
                    hf_part = out_arr.copy()
                    sl_kind = None
            elif isinstance(sl, tuple) and sl[0] == "rows":
                # indexer: HF tensor is [912? no: q+k rows]; gguf q = first half, k = second half
                h = base.shape[0] // 2
                hf_part = (out_arr[:h] if sl[1] == 0 else out_arr[h:]).copy()
                sl_kind = "rows_half"
            else:
                hf_part = out_arr.copy()
                sl_kind = None
            Wg = hf_to_gguf(hf_part, kind)
            if not a.verify_only:
                if schema.get("bake_when", "before_deltas") == "before_deltas":
                    Wg = apply_bake(Wg, schema.get("bake_edits"), g, schema)
                for stg in lora_stage_objs:
                    d = lora_delta(stg, schema, g, Wg.shape)
                    if d is not None:
                        Wg = Wg + d
                if g == "output.weight":
                    for stg in stage_objs:
                        s = output_style_delta(stg, schema, Wg.shape)
                        if s is not None:
                            Wg = Wg + s
                if schema.get("bake_when", "before_deltas") != "before_deltas":
                    Wg = apply_bake(Wg, schema.get("bake_edits"), g, schema)
            if ud is not None:
                ref, tname = ud.dequant(g)
                if ref.shape != Wg.shape:
                    raise ValueError("%s: UD GGUF shape %s != reconstructed GGUF-space %s" % (g, ref.shape, Wg.shape))
                rel = float(np.sqrt(np.mean((Wg - ref) ** 2)) / max(np.sqrt(np.mean(ref.astype(np.float64) ** 2)), 1e-30))
                verify_rows.append({"tensor": g, "kind": "targeted", "gguf_type": tname,
                                    "rel_rms_vs_ud": rel, "tol": a.tol_targeted, "pass": rel <= a.tol_targeted})
                print("verify %-44s relRMS %.4f (tol %.3f) %s" % (g, rel, a.tol_targeted, "ok" if rel <= a.tol_targeted else "FAIL"))
            back = gguf_vals_to_hf(Wg, kind)
            if sl_kind == "fused_half":
                E, N2, K = out_arr.shape
                if role == "gate":
                    out_arr[:, :N2 // 2] = back
                else:
                    out_arr[:, N2 // 2:] = back
            elif sl_kind == "rows_half":
                h = out_arr.shape[0] // 2
                if sl[1] == 0:
                    out_arr[:h] = back
                else:
                    out_arr[h:] = back
            else:
                out_arr = back
        return out_arr

    if not a.verify_only:
        outdir = pathlib.Path(a.out)
        outdir.mkdir(parents=True, exist_ok=True)
        # write shards preserving the source shard map (shapes unchanged);
        # rebuild only this shard's targeted tensors (bounded memory)
        by_shard = {}
        for n, s in index.items():
            by_shard.setdefault(s, []).append(n)
        for shard in sorted(by_shard):
            rebuilt = {}
            for n in by_shard[shard]:
                if n in eff_by_hf:
                    print("merging %s ..." % n, flush=True)
                    rebuilt[n] = C.f32_to_bf16(process_hf_tensor(n))
            src = C.SafetensorsFile(pathlib.Path(a.hf_dir) / shard)
            entries = []
            offset = 0
            for n in by_shard[shard]:
                t = src.tensors[n]
                nb = int(np.prod(t["shape"])) * _ST_DTYPE_SIZE[t["dtype"]] if t["shape"] else _ST_DTYPE_SIZE[t["dtype"]]
                entries.append((n, t["dtype"], list(t["shape"]), offset, offset + nb))
                offset += nb
            header = {n: {"dtype": d, "shape": shp, "data_offsets": [o0, o1]} for n, d, shp, o0, o1 in entries}
            if src.meta:
                header["__metadata__"] = src.meta
            hj = json.dumps(header).encode()
            hj += b" " * ((8 - (8 + len(hj)) % 8) % 8)
            with open(outdir / shard, "wb") as f:
                f.write(struct_pack_header(hj))
                for (n, d, shp, o0, o1) in entries:
                    if n in rebuilt:
                        f.write(rebuilt[n].tobytes())
                    else:
                        f.write(src.raw(n))
            print("wrote %s (%d tensors, %d rebuilt)" % (shard, len(entries), len(rebuilt)))
        for extra in sorted(pathlib.Path(a.hf_dir).glob("*.json")):
            if extra.name != "model.safetensors.index.json":
                (outdir / extra.name).write_bytes(extra.read_bytes())
        src_idx = pathlib.Path(a.hf_dir) / "model.safetensors.index.json"
        if src_idx.is_file():
            (outdir / "model.safetensors.index.json").write_text(src_idx.read_text())
        else:
            (outdir / "model.safetensors.index.json").write_text(json.dumps(
                {"weight_map": index, "metadata": {"total_size": sum(
                    int(np.prod(C.SafetensorsFile(pathlib.Path(a.hf_dir) / s).tensors[n]["shape"]))
                    * _ST_DTYPE_SIZE[C.SafetensorsFile(pathlib.Path(a.hf_dir) / s).tensors[n]["dtype"]]
                    for n, s in index.items())}}, indent=1) + "\n")
        # untargeted exactness sample (byte-identical to base BF16)
        rng = np.random.default_rng(a.seed)
        names = [n for n in index if n not in eff_by_hf]
        sample = list(rng.choice(names, size=min(a.verify_untargeted_sample, len(names)), replace=False)) \
            if names else []
        for n in sample:
            s_src = C.SafetensorsFile(pathlib.Path(a.hf_dir) / index[n])
            s_out = C.SafetensorsFile(outdir / index[n])
            same = s_src.raw(n) == s_out.raw(n)
            verify_rows.append({"tensor": n, "kind": "untargeted-byte-exact", "pass": bool(same)})
            print("untargeted %-44s byte-identical: %s" % (n, same))
        _report(a, outdir, verify_rows, ud, targets, eff_by_hf, index)
        return 0 if all(r["pass"] for r in verify_rows) else 2

    # verify-only
    for hf_name in sorted(eff_by_hf):
        process_hf_tensor(hf_name)
    _report(a, pathlib.Path(a.out), verify_rows, ud, targets, eff_by_hf, index)
    return 0 if all(r["pass"] for r in verify_rows) else 2


_ST_DTYPE_SIZE = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "U8": 1, "I8": 1, "BOOL": 1}


def struct_pack_header(hj: bytes) -> bytes:
    import struct as _s
    return _s.pack("<Q", len(hj)) + hj


def _report(a, outdir, verify_rows, ud, targets, eff_by_hf, index):
    bad = [r for r in verify_rows if not r["pass"]]
    rep = {"n_targeted": len(targets), "checks": verify_rows, "verdict": "PASS" if not bad else "FAIL"}
    (pathlib.Path(outdir) / "reconstruct_verify.json").write_text(json.dumps(rep, indent=1) + "\n")
    print("reconstruction verification: %s (%d targeted, %d failures) -> %s" %
          ("PASS" if not bad else "FAIL", len(targets), len(bad), pathlib.Path(outdir) / "reconstruct_verify.json"))


if __name__ == "__main__":
    sys.exit(main())
