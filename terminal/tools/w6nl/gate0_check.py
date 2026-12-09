"""gate0_check.py - Gate 0 (codebook-quality.md S4): per-cell held-out error.

For every pilot (layer x {gate, up}): activation-weighted error energy of
the w6nl candidate AND of the incumbent UD-Q6_K_XL tensors, both measured
against BF16 Unbound weights and scored on the SAME held-out Grams
(disjoint from the calibration dump - grams_convert.py output of a
separate corpus split).  Energy = tr(E H E^T) summed over experts, in
the rotated domain (the constant 128^2 factor cancels in every ratio).

Acceptance (pilot adaptation of Gate 0):
  * total candidate/incumbent error-energy ratio <= 1.0
  * no band of 4 pilot layers (in listed order: {8,12,16,20}, {24,28,32,36})
    above 1.5x
  * any single (layer, projection) above 2.0x is flagged (protection /
    rollback trigger per the quality report).
Exit code 0 = pass, 2 = fail (ratios printed either way).  Also reports
plain weight-MSE ratios and the top-20 per-expert absolute error-energy
contributors (candidates), which Gate 0 asks to be explained by the
protection list.

    python3 gate0_check.py --bf16-dir work-w6nl/bf16-unbound \
        --prod-gguf work-w6nl/prod/UD-Q6_K_XL-00001-of-0000N.gguf \
        --blocks-dir work-w6nl/blocks --grams-dir work-w6nl/grams-holdout \
        --out work-w6nl/gate0
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TOOLS))
import w6nl_common as C  # noqa: E402
import fit_w6nl as F  # noqa: E402


def load_strata_quants():
    try:
        import strata_quants as Q
        return Q
    except Exception as e:  # pragma: no cover
        raise SystemExit("gate0 needs terminal/tools/strata_quants.py on the path (%s)" % e)


def gguf_expert_dequant(gguf_paths, layer, role, Q):
    """UD-Q6_K_XL gate/up tensor blk.L.ffn_<role>_exps.weight dequantised
    to f32 [E, N, K].  GGUF dims are reversed ([K, N, E]); the flat byte
    order per expert is N rows of K contiguous values (iq_pack layer_blobs
    convention), which strata_quants reproduces row-wise."""
    import gguf_reader as G
    name = "blk.%d.ffn_%s_exps.weight" % (layer, role)
    for p in gguf_paths:
        g = G.GGUFFile(pathlib.Path(p))
        t = next((t for t in g.tensors if t.name == name), None)
        if t is None:
            continue
        mm = np.memmap(p, dtype=np.uint8, mode="r")
        raw = mm[g.data_start + t.offset: g.data_start + t.offset + t.expected_bytes()]
        vals = Q.dequantize(np.ascontiguousarray(raw), t.type_name)
        shp = [int(x) for x in t.shape]          # [K, N, E] in GGUF order
        if len(shp) != 3:
            raise ValueError("%s: shape %s" % (name, shp))
        K, N, E = shp
        return vals.reshape(E, N, K).astype(np.float32)
    raise FileNotFoundError("%s not found in any of %s" % (name, gguf_paths))


def energy(E_rot_rows: np.ndarray, H: np.ndarray) -> float:
    return F.h_error_energy(E_rot_rows, H)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bf16-dir", required=True)
    ap.add_argument("--prod-gguf", required=True, help="shard 1 (siblings auto-discovered)")
    ap.add_argument("--blocks-dir", required=True)
    ap.add_argument("--grams-dir", required=True, help="HELD-OUT grams (disjoint corpus split)")
    ap.add_argument("--ladder-in", help="default: <blocks-dir>/w6nl_ladder.bin")
    ap.add_argument("--layers", default=",".join(map(str, C.PILOT_LAYERS)))
    ap.add_argument("--experts", help="expert subset (default all)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Q = load_strata_quants()
    layers = [int(x) for x in a.layers.split(",") if x.strip()]
    ladder_path = a.ladder_in or str(pathlib.Path(a.blocks_dir) / "w6nl_ladder.bin")
    mags = C.load_ladder(ladder_path)
    bf16 = F.BF16Experts(a.bf16_dir)

    import re
    first = pathlib.Path(a.prod_gguf)
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", first.name)
    gguf_paths = [first]
    if m:
        tot = int(m.group(2))
        gguf_paths = [first.with_name(first.name[:m.start()] + "-%05d-of-%05d.gguf" % (i, tot))
                      for i in range(1, tot + 1)]

    def sel(E):
        if not a.experts:
            return np.arange(E)
        s = np.empty(0, dtype=int)
        for tok in a.experts.split(","):
            if "-" in tok:
                lo, hi = tok.split("-")
                s = np.concatenate([s, np.arange(int(lo), int(hi) + 1)])
            else:
                s = np.append(s, int(tok))
        return np.sort(s)

    report = {"layers": {}, "bands": {}, "totals": {}}
    top_experts = []          # (cand energy, layer, proj, expert)
    tot_c = tot_i = 0.0
    band_of = {}
    for bi in range(0, len(layers), 4):
        for L in layers[bi:bi + 4]:
            band_of[L] = "band%d" % (bi // 4)
    band_acc = {}
    worst = []
    for L in layers:
        H = np.load(pathlib.Path(a.grams_dir) / ("gram_L%d_gu.npy" % L)).astype(np.float64)
        lm = {}
        blocks = np.memmap(pathlib.Path(a.blocks_dir) / ("w6_blocks_L%d.bin" % L), dtype=np.uint8, mode="r")
        for role in ("gate", "up"):
            Wref = bf16.tensor_f32(L, role)                    # [E,N,K]
            E, N, K = Wref.shape
            rb = C.w6_row_bytes(K)
            es = sel(E)
            Winc = gguf_expert_dequant(gguf_paths, L, role, Q)
            c_e = i_e = ref_e = 0.0
            wm_c = wm_i = wm_ref = 0.0
            for e in es:
                off = (int(e) * 2 + (0 if role == "gate" else 1)) * N * rb
                blk = np.asarray(blocks[off:off + N * rb]).reshape(N, rb)
                codes, q = C.split_row_block(blk, K)
                Wcand = C.ifwht128_rows(C.dequant_rot(codes, q, mags))
                Wr = C.fwht128_rows(Wref[e])
                Wcr = C.fwht128_rows(Wcand)
                Wir = C.fwht128_rows(Winc[e])
                ce = energy(Wr - Wcr, H)
                ie = energy(Wr - Wir, H)
                re_ = energy(Wr, H)
                c_e += ce; i_e += ie; ref_e += re_
                top_experts.append((ce, L, role, int(e)))
                wm_c += float(np.sum((Wcand - Wref[e]).astype(np.float64) ** 2))
                wm_i += float(np.sum((Winc[e] - Wref[e]).astype(np.float64) ** 2))
                wm_ref += float(np.sum(Wref[e].astype(np.float64) ** 2))
            ratio = c_e / i_e if i_e > 0 else float("inf")
            lm[role] = {"energy_ratio_cand_over_incumbent": ratio,
                        "energy_sqrt_ratio": float(np.sqrt(ratio)) if np.isfinite(ratio) else None,
                        "cand_rel_energy_vs_bf16": c_e / ref_e if ref_e else None,
                        "inc_rel_energy_vs_bf16": i_e / ref_e if ref_e else None,
                        "weight_mse_ratio": (wm_c / wm_i if wm_i else None),
                        "cand_energy": c_e, "incumbent_energy": i_e}
            tot_c += c_e; tot_i += i_e
            b = band_acc.setdefault(band_of[L], [0.0, 0.0])
            b[0] += c_e; b[1] += i_e
            if ratio > 2.0:
                worst.append({"layer": L, "projection": role, "ratio": ratio})
            print("L%-3d %-5s energy ratio %.4f (cand/inc), weight-MSE ratio %s" %
                  (L, role, ratio, ("%.4f" % lm[role]["weight_mse_ratio"]) if lm[role]["weight_mse_ratio"] else "?"))
        report["layers"][str(L)] = lm
    total_ratio = tot_c / tot_i if tot_i else float("inf")
    report["totals"] = {"cand_energy": tot_c, "incumbent_energy": tot_i, "ratio": total_ratio}
    fails = []
    if total_ratio > 1.0:
        fails.append("total energy ratio %.3f > 1.0" % total_ratio)
    for bn, (c, i) in sorted(band_acc.items()):
        r = c / i if i else float("inf")
        report["bands"][bn] = {"ratio": r, "cand_energy": c, "incumbent_energy": i}
        if r > 1.5:
            fails.append("%s ratio %.3f > 1.5" % (bn, r))
    for w in worst:
        fails.append("worst-projection breach: L%d %s ratio %.3f > 2.0" % (w["layer"], w["projection"], w["ratio"]))
    report["worst_projections_over_2x"] = worst
    report["top20_candidate_experts"] = [
        {"cand_energy": c, "layer": L, "projection": r, "expert": e}
        for c, L, r, e in sorted(top_experts, reverse=True)[:20]]
    report["verdict"] = "PASS" if not fails else "FAIL"
    report["failures"] = fails
    (out / "gate0_report.json").write_text(json.dumps(report, indent=1) + "\n")
    lines = ["# Gate 0 report", "",
             "total energy ratio (cand/incumbent): %.4f  -> %s" % (total_ratio, report["verdict"])]
    for bn, b in sorted(report["bands"].items()):
        lines.append("- %s ratio %.4f" % (bn, b["ratio"]))
    for f in fails:
        lines.append("- FAIL: %s" % f)
    lines += ["", "Top candidate error-energy experts:"]
    for t in report["top20_candidate_experts"][:10]:
        lines.append("- L%d %s e%d: %.6g" % (t["layer"], t["projection"], t["expert"], t["cand_energy"]))
    (out / "gate0_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if not fails else 2


if __name__ == "__main__":
    sys.exit(main())
