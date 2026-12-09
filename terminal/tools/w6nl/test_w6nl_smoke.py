"""test_w6nl_smoke.py - tiny synthetic CPU smoke tests for the w6nl fitter math.

No GPU, no model files: random small tensors only.  Runnable directly
(`python3 test_w6nl_smoke.py`) or under pytest.  On this dev box numpy's
BLAS arch detection SIGILLs; prefix OPENBLAS_CORETYPE=HASWELL if you hit
that (bazzite is unaffected/as-installed).

Covers: FWHT128 orthogonality/order, E4M3 rounding + nz scale storage,
code packing LSB-first, rule=search scales judged as stored, RTN
roundtrip error, GPTQ vs RTN on an anisotropic Hessian, ladder DP
constraints, Gram rotation vs explicit block matrix, grams_convert on a
synthetic STRATA_ACT_DUMP bin, the pack writer on a synthetic production
pack, and reconstruct_bf16_unbound end-to-end on a tiny HF dir.
"""
from __future__ import annotations

import json
import pathlib
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w6nl_common as C  # noqa: E402
import fit_w6nl as F  # noqa: E402
import reconstruct_bf16_unbound as R  # noqa: E402


def test_fwht():
    assert np.abs(C.H128 @ C.H128 - 128 * np.eye(128)).max() == 0
    # butterfly order spot-check: first row is all +1 (widths 1..64 a+c/a-c)
    assert np.all(C.H128[0] == 1)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((7, 384)).astype(np.float32)
    assert np.abs(C.ifwht128_rows(C.fwht128_rows(x)) - x).max() < 1e-4


def test_e4m3_and_store():
    b, v = C.round_e4m3(np.array([1.0, 0.875, 448.0, 999.0, -2.0]))
    assert [hex(int(x)) for x in b] == ["0x38", "0x36", "0x7e", "0x7e", "0xc0"], b
    # exactness of every ladder magnitude in E4M3 (published table property)
    mags = C.PUBLISHED_MAGS
    bb, vv = C.round_e4m3(mags)
    assert np.allclose(vv, mags, rtol=0, atol=0)
    # nz clamp: tiny/zero scales store as smallest subnormal, never zero byte
    qb, se = C.store_scale(np.array([0.0, 1e-12, 0.01], dtype=np.float32))
    assert list(qb) == [1, 1, int(C.round_e4m3(np.array([0.64]))[0][0])], qb
    assert np.all(se > 0)


def test_pack_codes():
    rng = np.random.default_rng(2)
    codes = rng.integers(0, 64, (9, 512)).astype(np.uint8)
    assert np.array_equal(C.unpack_codes(C.pack_codes(codes), 512), codes)
    # LSB-first bit order, independently: byte0 = code0 | (code1&3)<<6
    one = np.zeros((1, 8), dtype=np.uint8)
    one[0, :4] = [0b100001, 0b000010, 0b111111, 0b000000]
    pk = C.pack_codes(one)[0]
    bits = []
    for byte in pk:
        bits += [(byte >> i) & 1 for i in range(8)]
    expect = []
    for c in one[0]:
        expect += [(int(c) >> i) & 1 for i in range(6)]
    assert bits == expect


def test_scale_search_and_rtn():
    rng = np.random.default_rng(3)
    W = (rng.standard_normal((64, 512)) * 0.02).astype(np.float32)
    W[0, :64] = 0.0                       # zero group -> nz-clamped tiny scale
    Wr = C.fwht128_rows(W)
    q, s, codes = C.search_scales(Wr, C.PUBLISHED_MAGS)
    assert (q != 0).all() and (s > 0).all()
    deq = C.dequant_rot(codes, q, C.PUBLISHED_MAGS)
    rel = float(np.sum((deq - Wr) ** 2) / np.sum(Wr.astype(np.float64) ** 2))
    assert rel < 0.005, rel
    # as-stored semantics: dequant from the STORED bytes must equal dequant_rot
    codes2, q2 = C.split_row_block(C.pack_row_block(codes, q), 512)
    assert np.array_equal(codes2, codes) and np.array_equal(q2, q)
    assert np.allclose(C.dequant_rot(codes2, q2, C.PUBLISHED_MAGS), deq)


def test_gptq_beats_rtn():
    rng = np.random.default_rng(1)
    K, R = 512, 128
    Qm, _ = np.linalg.qr(rng.standard_normal((K, K)))
    H = (Qm * np.logspace(0, -3, K)) @ Qm.T
    W = (rng.standard_normal((R, K)) * 0.02).astype(np.float32)
    Wr = C.fwht128_rows(W)
    q, s, codes_rtn = C.search_scales(Wr, C.PUBLISHED_MAGS)
    U, _ = F.gptq_factor(H.astype(np.float32), 0.01)
    codes_g = F.gptq_codes(Wr, C.PUBLISHED_MAGS, s, U)
    ref = F.h_error_energy(Wr, H)
    e_rtn = F.h_error_energy((Wr - C.dequant_rot(codes_rtn, q, C.PUBLISHED_MAGS)).astype(np.float32), H) / ref
    e_gptq = F.h_error_energy((Wr - C.dequant_rot(codes_g, q, C.PUBLISHED_MAGS)).astype(np.float32), H) / ref
    assert e_gptq < e_rtn * 0.8, (e_gptq, e_rtn)
    assert not np.array_equal(codes_g, codes_rtn)


def test_ladder_fit():
    rng = np.random.default_rng(4)
    vals = np.abs(rng.standard_normal(400000)).astype(np.float32)
    vals = vals / np.max(np.abs(rng.standard_normal(400000)))  # in [0,~1]
    vals = np.clip(vals, 0, 1)
    mags, scale, err = F.fit_ladder(F.hist_of(vals))
    assert np.all(np.diff(mags) > 0) and len(mags) == 32
    for v in mags:  # every magnitude E4M3-exact
        b, vv = C.round_e4m3(np.array([v]))
        assert float(vv[0]) == float(v), (v, vv)
    assert 0.98 <= mags[-1] / scale <= 1.02
    assert C.load_ladder(C.save_ladder(pathlib.Path(tempfile.mkdtemp()) / "lad.bin", mags)) is not None


def test_gram_rotate():
    rng = np.random.default_rng(5)
    G = rng.standard_normal((256, 256))
    G = G @ G.T
    Hblk = np.kron(np.eye(2), C.H128)
    assert np.abs(C.fwht128_gram(G) - Hblk @ G @ Hblk.T).max() < 1e-6


def test_jp_permutations():
    assert list(R.JP[:4]) == [0, 2, 4, 6] and list(R.JP[16:20]) == [1, 3, 5, 7]
    assert np.array_equal(R.JP[R.INVJP], np.arange(32))
    rng = np.random.default_rng(6)
    cases = {
        "jp_rows32": (rng.standard_normal((32, 16))).astype(np.float32),
        "jp_rows_all": (rng.standard_normal((4096, 8))).astype(np.float32),
        "jp_rows_value": (rng.standard_normal((8192, 8))).astype(np.float32),
        "jp_cols_heads": (rng.standard_normal((64, 2048))).astype(np.float32),
        "ssm_a": (rng.standard_normal(32) * 0.5).astype(np.float32),
    }
    for kind, x in cases.items():
        y = R.hf_to_gguf(x, kind)
        xr = R.gguf_vals_to_hf(y, kind)
        assert np.allclose(xr, x, atol=1e-5), kind


def _write_st(path, tensors, meta=None):
    """tensors: name -> (dtype_str, np_array) minimal safetensors writer."""
    header = {}
    off = 0
    blobs = []
    for name, (dt, arr) in tensors.items():
        raw = arr.tobytes()
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    if meta:
        header["__metadata__"] = dict(meta)
    hj = json.dumps(header).encode()
    hj += b" " * ((8 - (8 + len(hj)) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)) + hj)
        for b in blobs:
            f.write(b)


def _run(*args):
    r = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError("command failed %s\n%s\n%s" % (args, r.stdout[-2000:], r.stderr[-2000:]))
    return r


def test_grams_convert(tmp=None):
    d = pathlib.Path(tempfile.mkdtemp())
    rng = np.random.default_rng(7)
    n = 256
    X = rng.standard_normal((3000, n))
    cov = X.T @ X
    sq = np.sum(X * X, axis=0)
    (d / "act_L8_gu.bin").write_bytes(
        np.array([n, 3000], dtype="<i8").tobytes() + sq.astype("<f8").tobytes() + cov.astype("<f8").tobytes())
    out = d / "grams"
    _run(str(HERE / "grams_convert.py"), str(d), "--out", str(out), "--layers", "8")
    G = np.load(out / "gram_L8_gu.npy")
    assert G.shape == (n, n) and G.dtype == np.float32
    assert np.allclose(G, C.fwht128_gram(cov), rtol=1e-4, atol=1e-3)
    audit = json.loads((out / "coverage_audit.json").read_text())
    assert audit["counts_source"] is None and audit["own_frac"] == 0.0  # pooled-only, honestly reported


def test_pack_writer_synthetic():
    d = pathlib.Path(tempfile.mkdtemp())
    E, K, Nff, NL = 2, 256, 256, 3
    # per-expert slices: n_ff Q6_K rows of K (and n_embd rows of n_ff for down)
    gu_row = Nff * (210 * K // 256)
    dn_row = K * (210 * Nff // 256)
    blob = 2 * gu_row + dn_row
    prod = d / "prod"
    prod.mkdir()
    rng = np.random.default_rng(8)
    experts = bytearray()
    lines = ["# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off "
             "(n_expert %d, total %d; absolute offsets in fake.gguf)\n" % (E, NL * E * blob)]
    off = 0
    for L in range(NL):
        experts += rng.integers(0, 256, E * blob, dtype=np.uint8).tobytes()
        lines.append("%d 14 14 %d %d %d %d %d\n" % (L, off, blob, 0, E * gu_row, E * 2 * gu_row))
        off += E * blob
    (prod / "experts.bin").write_bytes(bytes(experts))
    (prod / "native_experts.txt").write_text("".join(lines))
    (prod / "dense.bin").write_bytes(b"dense!")
    tok = prod / "tokenizer"
    tok.mkdir()
    (tok / "vocab.json").write_text("{}")
    blocks_dir = d / "blocks"
    blocks_dir.mkdir()
    C.save_ladder(blocks_dir / "w6nl_ladder.bin", C.PUBLISHED_MAGS)
    w6row = C.w6_row_bytes(K)
    blk = rng.integers(0, 256, E * 2 * Nff * w6row, dtype=np.uint8)
    (blocks_dir / "w6_blocks_L1.bin").write_bytes(blk.tobytes())
    out = d / "pack"
    _run(str(HERE / "pack_w6nl_pilot.py"), "--prod-pack", str(prod), "--blocks-dir", str(blocks_dir),
         "--out", str(out), "--layers", "1", "--n-embd", str(K), "--n-ff", str(Nff))
    ob = (out / "experts.bin").read_bytes()
    pb = bytes(experts)
    oblob = 2 * Nff * w6row + dn_row
    assert ob[0:blob * E] == pb[0:blob * E]                       # layer 0 byte-identical
    for e in range(E):                                            # pilot gu == blocks, per expert
        got_gu = ob[blob * E + e * (2 * Nff * w6row + dn_row): blob * E + e * (2 * Nff * w6row + dn_row) + 2 * Nff * w6row]
        assert got_gu == blk.tobytes()[e * 2 * Nff * w6row:(e + 1) * 2 * Nff * w6row]
        got = ob[blob * E + e * oblob + 2 * Nff * w6row: blob * E + (e + 1) * oblob]
        want = pb[blob * E + e * blob + 2 * gu_row: blob * E + (e + 1) * blob]
        assert got == want
    assert (out / "native_experts.txt").read_text().splitlines()[0].startswith("# strata native experts v6:")
    assert "VERIFY PASS" in _run(str(HERE / "pack_w6nl_pilot.py"), "--prod-pack", str(prod),
                                 "--blocks-dir", str(blocks_dir), "--out", str(out), "--layers", "1",
                                 "--n-embd", str(K), "--n-ff", str(Nff), "--verify-only").stdout


def test_reconstruct_tiny():
    # End-to-end reconstruct on HF-named adapters (bugs B1-B4) + fb_s1 stub (B5).
    d = pathlib.Path(tempfile.mkdtemp())
    rng = np.random.default_rng(9)
    bf = lambda a: C.f32_to_bf16(a.astype(np.float32))
    gate = rng.standard_normal((2, 4, 16)).astype(np.float32) * 0.05
    up = rng.standard_normal((2, 4, 16)).astype(np.float32) * 0.05
    down = rng.standard_normal((2, 16, 4)).astype(np.float32) * 0.05
    qkv_hf = rng.standard_normal((64, 8)).astype(np.float32) * 0.05
    lm = rng.standard_normal((8, 16)).astype(np.float32) * 0.05
    embd = rng.standard_normal((8, 16)).astype(np.float32)
    p = "model.language_model.layers.1."
    hf = d / "hf"
    hf.mkdir()
    _write_st(hf / "model.safetensors", {
        (p + "mlp.experts.gate_proj"): ("BF16", bf(gate)),
        (p + "mlp.experts.up_proj"): ("BF16", bf(up)),
        (p + "mlp.experts.down_proj"): ("BF16", bf(down)),
        (p + "linear_attn.in_proj_qkv.weight"): ("BF16", bf(qkv_hf)),
        "lm_head.weight": ("BF16", bf(lm)),
        "model.language_model.embed_tokens.weight": ("BF16", bf(embd)),
    })
    ad = d / "adapters"
    ad.mkdir()
    A2 = rng.standard_normal((2, 16)).astype(np.float32) * 0.01
    B2 = rng.standard_normal((4, 2)).astype(np.float32) * 0.01
    A1 = rng.standard_normal((2, 8)).astype(np.float32) * 0.01
    B1 = rng.standard_normal((64, 2)).astype(np.float32) * 0.01
    Al = rng.standard_normal((3, 16)).astype(np.float32) * 0.01
    Bl = rng.standard_normal((8, 3)).astype(np.float32) * 0.01
    S = rng.standard_normal((8, 16)).astype(np.float32) * 0.001
    # real bazzite expert keys are gu_A/gu_B (-> gate/up) and dn_A/dn_B
    # (-> down), generated from the .gu/.dn stems by {name}_A/B patterns
    A_dn = rng.standard_normal((2, 4)).astype(np.float32) * 0.01
    B_dn = rng.standard_normal((16, 2)).astype(np.float32) * 0.01
    q4 = {"q4lora": json.dumps({"alpha": 32.0, "r": 2, "expert_mode": "shared_h",
                                  "targets": ["experts"], "merge_scale": 1.0})}
    _write_st(ad / "stage01.safetensors", {
        (p + "mlp.experts.gu_A"): ("F32", A2),
        (p + "mlp.experts.gu_B"): ("F32", B2),
        (p + "mlp.experts.dn_A"): ("F32", A_dn),
        (p + "mlp.experts.dn_B"): ("F32", B_dn),
        (p + "linear_attn.in_proj_qkv.lora_A"): ("F32", A1),
        (p + "linear_attn.in_proj_qkv.lora_B"): ("F32", B1),
        "base_model.model.lm_head.lora_A": ("F32", Al),
        "base_model.model.lm_head.lora_B": ("F32", Bl),
        "lm_head_style_delta": ("F32", S),
    }, meta=q4)
    schema = {
        "adapter_key_patterns": {
            "lora_a": ["{name}.lora_A", "{name}_A"], "lora_b": ["{name}.lora_B", "{name}_B"],
            "alpha": [], "delta": []},
        "scale_mode": "alpha_over_r", "alpha": 32.0, "bake_when": "before_deltas",
        "bake_edits": [], "lora_stage_tags": ["stage01"],
        "lm_head_style_delta_substrings": ["lm_head_style_delta"]}
    (d / "schema.json").write_text(json.dumps(schema))
    out = d / "unbound"
    _run(str(HERE / "reconstruct_bf16_unbound.py"), "--hf-dir", str(hf), "--adapters-dir", str(ad),
         "--schema", str(d / "schema.json"), "--out", str(out))
    rec = C.SafetensorsFile(out / "model.safetensors")
    gate_out = rec.f32(p + "mlp.experts.gate_proj")
    expect = gate + 16.0 * (B2 @ A2)[None]          # B1 HF keys, B4 alpha/r=32/2, shared
    assert np.allclose(gate_out, expect, atol=2e-3), np.abs(gate_out - expect).max()
    up_out = rec.f32(p + "mlp.experts.up_proj")
    expect_up = up + 16.0 * (B2 @ A2)[None]         # same half-shaped gu adapter
    assert np.allclose(up_out, expect_up, atol=2e-3), np.abs(up_out - expect_up).max()
    down_out = rec.f32(p + "mlp.experts.down_proj")
    expect_down = down + 16.0 * (B_dn @ A_dn)[None]   # dn pair, NOT the gu pair
    assert np.allclose(down_out, expect_down, atol=2e-3), np.abs(down_out - expect_down).max()
    a_out = rec.f32(p + "linear_attn.in_proj_qkv.weight")
    # B2: delta permuted to GGUF space before adding -> exact in HF after round-trip
    expect_a = qkv_hf + 16.0 * (B1 @ A1)
    assert np.allclose(a_out, expect_a, atol=2e-3), np.abs(a_out - expect_a).max()
    lm_out = rec.f32("lm_head.weight")
    expect_lm = lm + Bl @ Al + S                    # B3: lm_head UNSCALED + style delta
    assert np.allclose(lm_out, expect_lm, atol=2e-3), np.abs(lm_out - expect_lm).max()
    src = C.SafetensorsFile(hf / "model.safetensors")
    assert src.raw("model.language_model.embed_tokens.weight") == \
        rec.raw("model.language_model.embed_tokens.weight")  # untargeted: byte-identical
    # B5 plumbing: stub fast_bake + fake torch (no real torch on this box)
    kit = d / "kit"
    kit.mkdir()
    (kit / "fast_bake.py").write_text(
        "def basis_for(kind=None, cls=None, **kw):\n"
        "    return (kind, cls)\n"
        "def edit_(t, basis, s=None, norm_preserve=False, **kw):\n"
        "    t *= (1.0 + float(s if s is not None else 0.0))\n"
        "    return t\n")
    import types as _types
    fake_torch = _types.ModuleType("torch")
    fake_torch.from_numpy = lambda a: a
    sys.modules["torch"] = fake_torch
    try:
        W = np.ones((4, 8), dtype=np.float32)
        got = R.apply_bake(W, [{"tensor": "blk.10.ssm_out.weight", "op": "fb_s1",
                                 "s1_kind": "delta", "s1_cls": "attn", "s": 0.5}],
                           "blk.10.ssm_out.weight", {"bake_kit_dir": str(kit)})
        assert np.allclose(got, 1.5, atol=1e-6), got
        assert R._FB_BASIS_CACHE  # basis precomputed + cached via FB.basis_for
    finally:
        del sys.modules["torch"]
        R._FB_BASIS_CACHE.clear()
        if str(kit) in sys.path:
            sys.path.remove(str(kit))


def test_expert_adapter_keys_inventory():
    # Real bazzite expert keys {pfx}.gu_A/B, {pfx}.dn_A/B (not .lora_A):
    # extraction -> reverse-map -> pair loading must resolve all three
    # routed projections, with down loading dn (never gu).
    rng = np.random.default_rng(11)
    pats = {"lora_a": ["{name}.lora_A", "{name}_A"],
            "lora_b": ["{name}.lora_B", "{name}_B"], "alpha": [], "delta": []}
    schema = {"adapter_key_patterns": pats, "scale_mode": "alpha_over_r",
              "alpha": 32.0, "bake_edits": [],
              "lora_stage_tags": ["stage01", "stage02"]}
    p10 = "model.language_model.layers.10."
    p0 = "model.language_model.layers.0."
    p11 = "model.language_model.layers.11."
    # extraction: longest suffix wins (dense .lora_A not truncated to ...lora)
    names = {p10 + "mlp.experts.gu_A", p0 + "mlp.experts.dn_A",
             p10 + "self_attn.q_proj.lora_A",
             p10 + "mlp.shared_expert.down_proj.lora_A",
             "base_model.model.lm_head.lora_A", "unrelated_A_log"}
    bases = R._extract_adapter_bases(names, pats["lora_a"])
    assert bases == {p10 + "mlp.experts.gu", p0 + "mlp.experts.dn",
                     p10 + "self_attn.q_proj",
                     p10 + "mlp.shared_expert.down_proj",
                     "base_model.model.lm_head"}, bases
    # reverse-map: gu stem -> both gate+up halves, dn stem -> down only
    assert R.hf_base_to_ggufs(p10 + "mlp.experts.gu") == \
        ["blk.10.ffn_gate_exps.weight", "blk.10.ffn_up_exps.weight"]
    assert R.hf_base_to_ggufs(p0 + "mlp.experts.dn") == ["blk.0.ffn_down_exps.weight"]
    assert R.gguf_adapter_info("blk.10.ffn_gate_exps.weight") == (p10 + "mlp.experts.gu", "gate")
    assert R.gguf_adapter_info("blk.0.ffn_down_exps.weight") == (p0 + "mlp.experts.dn", None)
    # the committed schema files themselves must carry the _A/B patterns
    for fn in ("reconstruct_schema.json", "reconstruct_schema.example.json"):
        real = json.loads((HERE / fn).read_text())["adapter_key_patterns"]
        assert real["lora_a"] == pats["lora_a"] and real["lora_b"] == pats["lora_b"], fn
    # inventory planning over 2 synthetic stages
    d = pathlib.Path(tempfile.mkdtemp())
    ad = d / "adapters"
    ad.mkdir()
    q4 = {"q4lora": json.dumps({"alpha": 32.0, "r": 16, "expert_mode": "shared_h",
                                 "targets": ["experts"], "merge_scale": 1.0})}
    one = np.zeros((2,), dtype=np.float32)
    keys = [p10 + "mlp.experts.gu_A", p10 + "mlp.experts.gu_B",
            p10 + "mlp.experts.dn_A", p10 + "mlp.experts.dn_B",
            p0 + "mlp.experts.dn_A", p0 + "mlp.experts.dn_B",
            p10 + "self_attn.q_proj.lora_A", p10 + "self_attn.q_proj.lora_B",
            p11 + "mlp.shared_expert.down_proj.lora_A",
            p11 + "mlp.shared_expert.down_proj.lora_B",
            "base_model.model.lm_head.lora_A",
            "base_model.model.lm_head.lora_B"]
    for stage in ("stage01.safetensors", "stage02.safetensors"):
        _write_st(ad / stage, {k: ("F32", one) for k in keys}, meta=q4)
    inv = R.inventory(str(ad), None, schema)
    planned = inv["planned_targets"]
    both = {"stage01.safetensors", "stage02.safetensors"}
    stages_of = lambda g: {x.split(":")[0] for x in planned[g]}  # noqa: E731
    for g in ("blk.10.ffn_gate_exps.weight", "blk.10.ffn_up_exps.weight",
              "blk.10.ffn_down_exps.weight", "blk.0.ffn_down_exps.weight",
              "blk.11.ffn_down_shexp.weight", "blk.10.attn_q.weight",
              "output.weight"):
        assert stages_of(g) == both, (g, planned.get(g))
    assert any(x.endswith(":" + p10 + "mlp.experts.gu")
               for x in planned["blk.10.ffn_gate_exps.weight"])
    assert any(x.endswith(":" + p10 + "mlp.experts.dn")
               for x in planned["blk.10.ffn_down_exps.weight"])
    assert not any(k.startswith("??") for k in planned), \
        [k for k in planned if k.startswith("??")]
    # pair loading + deltas: down composes dn_A/B, gate/up the gu halves.
    # (loading gu for down would raise on shape or give these values != dn.)
    dd = d / "delta"
    dd.mkdir()
    A_gu = rng.standard_normal((2, 5)).astype(np.float32) * 0.01    # [r, H]
    B_gu = rng.standard_normal((2, 6, 2)).astype(np.float32) * 0.01  # [E, 2I, r]
    A_dn = rng.standard_normal((2, 3)).astype(np.float32) * 0.01    # [r, I]
    B_dn = rng.standard_normal((2, 5, 2)).astype(np.float32) * 0.01  # [E, H, r]
    q4d = {"q4lora": json.dumps({"alpha": 32.0, "r": 2, "expert_mode": "shared_h",
                                 "targets": ["experts"], "merge_scale": 1.0})}
    _write_st(dd / "stage01.safetensors", {
        (p10 + "mlp.experts.gu_A"): ("F32", A_gu),
        (p10 + "mlp.experts.gu_B"): ("F32", B_gu),
        (p10 + "mlp.experts.dn_A"): ("F32", A_dn),
        (p10 + "mlp.experts.dn_B"): ("F32", B_dn)}, meta=q4d)
    st = C.SafetensorsFile(dd / "stage01.safetensors")
    A, B = R._load_lora_pair(st, schema, p10 + "mlp.experts.dn")
    assert np.array_equal(A, A_dn) and np.array_equal(B, B_dn)
    A, B = R._load_lora_pair(st, schema, p10 + "mlp.experts.gu")
    assert np.array_equal(A, A_gu) and np.array_equal(B, B_gu)
    fused = np.einsum("eor,erk->eok", B_gu,
                      np.broadcast_to(A_gu, (2,) + A_gu.shape)) * 16.0
    gate = R.lora_delta(st, schema, "blk.10.ffn_gate_exps.weight", (2, 3, 5))
    assert np.allclose(gate, fused[:, :3], atol=1e-5, rtol=1e-4)
    up = R.lora_delta(st, schema, "blk.10.ffn_up_exps.weight", (2, 3, 5))
    assert np.allclose(up, fused[:, 3:], atol=1e-5, rtol=1e-4)
    dn_exp = np.einsum("eor,erk->eok", B_dn,
                       np.broadcast_to(A_dn, (2,) + A_dn.shape)) * 16.0
    down = R.lora_delta(st, schema, "blk.10.ffn_down_exps.weight", (2, 5, 3))
    assert np.allclose(down, dn_exp, atol=1e-5, rtol=1e-4)
    # joint fused-HF path loads the same gu pair via the .gu stem
    assert np.allclose(R._fused_gu_delta(st, schema, p10 + "mlp.experts.gu", 2, 6, 5),
                       fused, atol=1e-5, rtol=1e-4)


ALL = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    failed = 0
    for fn in ALL:
        try:
            fn()
            print("PASS %s" % fn.__name__)
        except Exception as e:
            failed += 1
            print("FAIL %s: %s" % (fn.__name__, e))
            import traceback
            traceback.print_exc()
    print("%d/%d passed" % (len(ALL) - failed, len(ALL)))
    sys.exit(1 if failed else 0)
