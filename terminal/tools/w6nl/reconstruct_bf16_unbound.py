"""reconstruct_bf16_unbound.py - BF16 Unbound = stock Qwen BF16 base + the
Unbound LoRA delta chain applied in fp32 (coordinator directive; NOT
Unsloth weights, NOT stock Qwen as final).

Semantics (from the coordinator's facts about work-unbound-lora/
gguf_merge_unbound.py, the only-on-bazzite script that produced UD-Q6_K_XL
Unbound by merging adapters stages 01-10 onto GGUF shards in fp32):

    dequantise targeted tensors to fp32 -> apply bake edits + summed LoRA
    deltas (qwen4exp JP head permutations for GDN tensors) -> requantise.

This script replays that merge starting from the HF BF16 base
(Qwen/Qwen4-35B-A3B, substrate only) instead of the dequantised GGUF, so
untargeted tensors keep their exact BF16 values and targeted tensors are
the fp32 merge rounded once to BF16 - the input the w6nl fitter needs.
Work happens in GGUF tensor space (where the adapters were applied:
HF->GGUF JP permutations and the 1+w norm bakes are ported from
terminal/tools/qwen4_strata_to_gguf.py, which encodes the same layout
conversions), deltas are applied per stage in filename order, and the
result is permuted back to HF layout/names for output.

WHAT THIS SCRIPT CANNOT SEE (flagged, never guessed): the adapter safetensors'
key schema, the alpha/scale convention, the bake-edit list and whether
bakes run before or after the deltas, and whether deltas for experts are
shared or per-expert.  Those live in gguf_merge_unbound.py on bazzite.
They are transcribed into a schema JSON (see
reconstruct_schema.example.json); --inventory dumps the adapter tensors
so the schema can be written from evidence, and apply mode REFUSES to
run without one.  Coordinator questions are listed in RUNBOOK.md.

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


def lora_delta(st: C.SafetensorsFile, schema, gguf_name, Wshape):
    """One stage's delta for a GGUF tensor, fp32, or None if this stage
    does not target it.  Shape logic supports [N,K] and [E,N,K] bases with
    shared or per-expert A/B and full-delta tensors; anything else raises."""
    pats = schema.get("adapter_key_patterns", {})
    if schema.get("delta_tensors"):
        dk = find_key(st.tensors, pats.get("delta"), gguf_name)
        if dk is not None:
            d = st.f32(dk)
            if d.shape != tuple(Wshape):
                raise ValueError("%s in %s: delta shape %s != base %s" % (dk, st.path, d.shape, Wshape))
            return d
    ak = find_key(st.tensors, pats.get("lora_a"), gguf_name)
    bk = find_key(st.tensors, pats.get("lora_b"), gguf_name)
    if (ak is None) != (bk is None):
        raise ValueError("%s: stage %s has only one of lora_A/lora_B (%s/%s)" % (gguf_name, st.path, ak, bk))
    if ak is None:
        return None
    A, B = st.f32(ak), st.f32(bk)
    alpha = None
    alk = find_key(st.tensors, pats.get("alpha"), gguf_name)
    if alk is not None:
        alpha = float(st.f32(alk).ravel()[0])
    elif st.meta.get("lora_alpha"):
        alpha = float(st.meta["lora_alpha"])
    elif schema.get("alpha") is not None:
        alpha = float(schema["alpha"])
    mode = schema.get("scale_mode", "one")
    if mode == "one":
        scale = 1.0
    elif alpha is None:
        raise ValueError("%s: scale_mode %r needs an alpha (schema/adapter/meta)" % (gguf_name, mode))
    elif mode == "alpha_over_r":
        scale = None  # applied with r below
    elif mode == "alpha":
        scale = alpha
    else:
        raise ValueError("unknown scale_mode %r" % mode)

    def finish(D, r):
        s = (alpha / r) if mode == "alpha_over_r" else scale
        return (D * np.float32(s)).astype(np.float32)

    if len(Wshape) == 2:
        N, K = Wshape
        if A.ndim == 2 and B.ndim == 2 and A.shape[1] == K and B.shape == (N, A.shape[0]):
            return finish(B @ A, A.shape[0])
        if A.ndim == 2 and B.ndim == 2 and A.shape[0] == K and B.shape == (A.shape[1], N):
            return finish(B.T @ A.T, A.shape[1])
        raise ValueError("%s: A %s B %s do not compose to %s" % (gguf_name, A.shape, B.shape, Wshape))
    if len(Wshape) == 3:
        E, N, K = Wshape
        if A.ndim == 2 and B.ndim == 2 and A.shape[1] == K and B.shape == (N, A.shape[0]):
            return finish((B @ A)[None], A.shape[0])       # shared across experts
        if A.ndim == 3 and B.ndim == 3 and A.shape == (E, A.shape[1], K) and B.shape == (E, N, A.shape[1]):
            return finish(np.einsum("eor,erk->eok", B, A), A.shape[1])
        raise ValueError("%s: A %s B %s do not compose to %s (shared or per-expert expected)" %
                         (gguf_name, A.shape, B.shape, Wshape))
    raise ValueError("%s: base shape %s unsupported" % (gguf_name, Wshape))


def apply_bake(W, edits, gguf_name):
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
        else:
            raise ValueError("bake edit op %r not implemented (schema %s)" % (op, gguf_name))
    return W


# ------------------------------------------------------------------ main ---
def inventory(adapters_dir, out_path=None, schema=None, hf_index=None):
    inv = {"stages": []}
    for p in adapter_files(adapters_dir):
        st = C.SafetensorsFile(p)
        tensors = {n: {"shape": t["shape"], "dtype": t["dtype"]} for n, t in sorted(st.tensors.items())}
        inv["stages"].append({"file": p.name, "metadata": st.meta, "tensors": tensors})
        print("%s: %d tensors, metadata %s" % (p.name, len(tensors), st.meta))
    if schema is not None:
        pats = schema.get("adapter_key_patterns", {})
        planned = {}
        for s in inv["stages"]:
            names = set(s["tensors"])
            for tmpl_field in ("lora_a", "lora_b", "delta"):
                for tmpl in pats.get(tmpl_field, []) or []:
                    pre, post = tmpl.split("{name}", 1) if "{name}" in tmpl else (tmpl, "")
                    for n in names:
                        if n.startswith(pre) and n.endswith(post):
                            g = n[len(pre): len(n) - len(post) if post else len(n)]
                            planned.setdefault(g, []).append(s["file"])
        inv["planned_targets"] = {k: sorted(set(v)) for k, v in sorted(planned.items())}
        print("planned targeted GGUF tensors: %d" % len(inv["planned_targets"]))
        for g, stages in inv["planned_targets"].items():
            try:
                hf, kind, sl = gguf_to_hf(g)
            except ValueError as e:
                print("  !! %s: %s" % (g, e))
                continue
            print("  %-46s stages=%s -> %s (%s, %s)" % (g, len(stages), hf, kind, sl))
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

    # targeted GGUF tensors from the schema patterns over the actual stages
    stage_files = adapter_files(a.adapters_dir) if a.adapters_dir else []
    stage_objs = [C.SafetensorsFile(p) for p in stage_files]
    targets = []
    if schema:
        pats = schema.get("adapter_key_patterns", {})
        all_names = set()
        for st in stage_objs:
            all_names.update(st.tensors)
        cand = set()
        for field in ("lora_a", "lora_b", "delta"):
            for tmpl in pats.get(field, []) or []:
                pre, post = tmpl.split("{name}", 1) if "{name}" in tmpl else (tmpl, "")
                for n in all_names:
                    if n.startswith(pre) and n.endswith(post):
                        cand.add(n[len(pre): len(n) - len(post) if post else len(n)])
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

    def process_hf_tensor(hf_name):
        """Reconstructed fp32 HF tensor (only targeted ones are called)."""
        shard = index[hf_name]
        st = C.SafetensorsFile(pathlib.Path(a.hf_dir) / shard) if not a.verify_only else \
            C.SafetensorsFile(pathlib.Path(a.out) / shard)
        base = st.f32(hf_name)
        out_arr = base.copy()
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
                if schema.get("bake_when") == "before_deltas":
                    Wg = apply_bake(Wg, schema.get("bake_edits"), g)
                for stg in stage_objs:
                    d = lora_delta(stg, schema, g, Wg.shape)
                    if d is not None:
                        Wg = Wg + d
                if schema.get("bake_when") in (None, "after_deltas"):
                    Wg = apply_bake(Wg, schema.get("bake_edits"), g)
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
