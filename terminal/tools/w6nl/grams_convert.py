"""grams_convert.py - STRATA_ACT_DUMP bins -> rotated-domain Grams + coverage audit.

What the engine emits today (engine/src/kernels/cpu/native_expert.cpp,
ActDump, rev e1ab59a45): per layer, POOLED over experts, files
`<prefix>_L<l>_{gu,dn}.bin` = int64 n, int64 count (records), f64 sum x^2
[n], and with STRATA_ACT_DUMP_COV=1 f64 sum x x^T [n*n] row-major.  `gu`
is recorded once per token (the gate/up input), `dn` once per routed
expert (the SwiGLU output).  Recording happens in the basis the experts
use: after the Hadamard rotation for folded packs (normalised,
hadamard_rotate), plain otherwise.  There is NO per-expert dump in the
engine at this revision - see "Per-expert extension" in RUNBOOK.md for
the exact hook change this converter expects, and the file naming it
produces: `<prefix>_L<l>_{gu,dn}_e<expert>.bin`, same binary layout.

This converter:

  * merges any number of dump directories (sums; like trellis/merge_dumps.py),
  * rotates each covariance into the fitter's domain: FWHT128 UNNORMALIZED
    along K (w6nl_common.fwht128_gram).  --basis plain (default; the
    calibration run on the production pack records unrotated), 
    hadamard-normalized (folded-pack run: G_rot = 128 * G_recorded, a
    global scalar GPTQ is invariant to), or fwht128 (already rotated).
  * writes gram_L<l>_gu.npy (+ _dn, and _e<expert> variants when present)
    as float32 [K,K] (the raw sum xx^T, NOT divided by count - GPTQ is
    scale-invariant; Gate 0 ratios are too), grams_meta.json, and
    per_expert_counts.json when per-expert dumps or a routing-counts CSV
    are available.
  * audits coverage: fraction of routed rows whose expert has its own
    Gram (>= --min-own-rows records; quality target >=95% at >=2048 rows,
    fitter threshold 4096 per the pilot contract).  With pooled-only
    dumps (the engine as-is) the audit reports own-coverage 0% BY
    CONSTRUCTION and says so - pooled Grams are the slice-1 path for
    gate/up (Radiance pools gate_up Grams in production too), the own-
    Gram target only becomes reachable with the per-expert extension.

    python3 grams_convert.py DIR [DIR...] --out work-w6nl/grams \
        --layers 8,12,16,20,24,28,32,36
    python3 grams_convert.py DIR --out ... --routing-counts counts.csv
        # counts.csv: layer,expert,count  (one row per expert)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w6nl_common as C  # noqa: E402

RE_POOLED = re.compile(r"^act_L(\d+)_(gu|dn)\.bin$")
RE_EXPERT = re.compile(r"^act_L(\d+)_(gu|dn)_e(\d+)\.bin$")


def parse_dump(path: pathlib.Path):
    """Engine dump bin -> (n, count, sq f64 [n], cov f64 [n,n] or None)."""
    raw = path.read_bytes()
    if len(raw) < 16:
        raise ValueError("%s: too small for an ActDump header" % path)
    n, count = np.frombuffer(raw[:16], dtype="<i8")
    n, count = int(n), int(count)
    need = 16 + 8 * n
    if len(raw) < need:
        raise ValueError("%s: truncated (want >= %d B, got %d)" % (path, need, len(raw)))
    sq = np.frombuffer(raw[16:need], dtype="<f8").astype(np.float64)
    cov = None
    if len(raw) >= need + 8 * n * n:
        cov = np.frombuffer(raw[need:need + 8 * n * n], dtype="<f8").astype(np.float64).reshape(n, n)
    return n, count, sq, cov


def rotate_cov(cov, sq, count, basis, allow_diag):
    """Covariance (or diag approximation) -> FWHT128-domain Gram f32.
    Returns (G f32, diag_only bool)."""
    if basis == "fwht128":
        G = cov
        diag_only = False
    elif basis == "hadamard-normalized":
        # recorded in H/sqrt(128) basis: G_rot_unnorm = 128 * G_recorded
        # (scalar factor; kept exact for Gate 0 bookkeeping)
        G = cov * 128.0 if cov is not None else None
        diag_only = False
    else:  # plain
        G = C.fwht128_gram(cov) if cov is not None else None
        diag_only = False
    if G is None:
        if not allow_diag:
            raise ValueError("dump has no covariance (rerun with STRATA_ACT_DUMP_COV=1) "
                             "or pass --allow-diag for a diagonal approximation")
        # G ~ diag(sq/count) in the recorded basis, then rotate.
        d = sq / max(count, 1)
        if basis == "plain":
            G = C.fwht128_gram(np.diag(d))
        elif basis == "hadamard-normalized":
            G = 128.0 * np.diag(d)
        else:
            G = np.diag(d)
        diag_only = True
    return G.astype(np.float32), diag_only


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump_dirs", nargs="+", help="STRATA_ACT_DUMP output dirs (merged by summation)")
    ap.add_argument("--prefix", default="act", help="filename prefix the engine used (default act)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--basis", choices=("plain", "hadamard-normalized", "fwht128"), default="plain")
    ap.add_argument("--layers", help="comma list; default: every layer found in the dumps")
    ap.add_argument("--routing-counts", help="CSV layer,expert,count for the coverage audit")
    ap.add_argument("--min-own-rows", type=int, default=4096, help="own-Gram threshold (fitter contract)")
    ap.add_argument("--audit-rows", type=int, default=2048, help="quality-report audit threshold")
    ap.add_argument("--target-frac", type=float, default=0.95)
    ap.add_argument("--allow-diag", action="store_true", help="accept diagonal-only dumps (approximate)")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pat_pool = re.compile(r"^%s_L(\d+)_(gu|dn)\.bin$" % re.escape(a.prefix))
    pat_exp = re.compile(r"^%s_L(\d+)_(gu|dn)_e(\d+)\.bin$" % re.escape(a.prefix))

    # key: (layer, role, expert|None) -> accumulated (n, count, sq, cov, files, has_cov)
    acc = {}
    for d in a.dump_dirs:
        d = pathlib.Path(d)
        if not d.is_dir():
            ap.error("dump dir %s does not exist" % d)
        for p in sorted(d.glob(a.prefix + "_L*.bin")):
            m = pat_exp.match(p.name)
            expert = None
            if m:
                layer, role, expert = int(m.group(1)), m.group(2), int(m.group(3))
            else:
                m = pat_pool.match(p.name)
                if not m:
                    continue
                layer, role = int(m.group(1)), m.group(2)
            if a.layers and layer not in [int(x) for x in a.layers.split(",")]:
                continue
            n, count, sq, cov = parse_dump(p)
            key = (layer, role, expert)
            if key not in acc:
                acc[key] = [n, 0, np.zeros(n), None, []]
            cur = acc[key]
            if cur[0] != n:
                ap.error("%s: n=%d disagrees with earlier dumps (n=%d)" % (p, n, cur[0]))
            cur[1] += count
            cur[2] += sq
            if cov is not None:
                cur[3] = cov.copy() if cur[3] is None else cur[3] + cov
            cur[4].append(str(p))
    if not acc:
        ap.error("no %s_L*.bin dumps found in %s" % (a.prefix, a.dump_dirs))

    meta = {"basis": a.basis, "layers": {}, "files": {}}
    expert_counts = {}   # str(layer) -> {str(expert): dn count}
    for (layer, role, expert) in sorted(acc, key=lambda k: (k[0], k[1], -1 if k[2] is None else k[2])):
        n, count, sq, cov, files = acc[(layer, role, expert)]
        G, diag_only = rotate_cov(cov, sq, count, a.basis, a.allow_diag)
        name = "gram_L%d_%s%s.npy" % (layer, role, "" if expert is None else "_e%d" % expert)
        np.save(out / name, G)
        sha = hashlib.sha256(G.tobytes()).hexdigest()[:16]
        meta["files"][name] = {"n": n, "count": count, "diag_only": diag_only, "sha256_16": sha,
                               "sources": files}
        meta["layers"].setdefault(str(layer), {})[role if expert is None else "%s_e%d" % (role, expert)] = count
        if expert is not None and role == "dn":
            expert_counts.setdefault(str(layer), {})[str(expert)] = count
        print("%-28s n=%d records=%d%s" % (name, n, count, " (diag approx)" if diag_only else ""))
    (out / "grams_meta.json").write_text(json.dumps(meta, indent=1) + "\n")

    # ---- routing counts for the audit -------------------------------------
    # dn records per expert if we have per-expert dumps; else the CSV;
    # else unavailable (pooled engine) - audit says so explicitly.
    counts_src = None
    if expert_counts:
        counts_source_data = expert_counts
        counts_src = "per-expert dumps (dn records)"
    elif a.routing_counts:
        counts_source_data = {}
        with open(a.routing_counts) as f:
            for row in csv.DictReader(f):
                counts_source_data.setdefault(row["layer"], {})[row["expert"]] = int(row["count"])
        counts_src = a.routing_counts
    else:
        counts_source_data = None

    audit = {"min_own_rows_fitter": a.min_own_rows, "audit_rows_quality": a.audit_rows,
             "target_frac": a.target_frac, "basis": a.basis}
    if counts_source_data:
        (out / "per_expert_counts.json").write_text(json.dumps(counts_source_data, indent=1) + "\n")
        for label, thr in (("fitter_4096", a.min_own_rows), ("quality_2048", a.audit_rows)):
            tot = own = 0
            per_layer = {}
            for L, cs in sorted(counts_source_data.items(), key=lambda kv: int(kv[0])):
                t = sum(cs.values())
                o = sum(c for c in cs.values() if c >= thr)
                per_layer[L] = {"routed_rows": t, "own_rows": o,
                                "own_frac": (o / t if t else 0.0)}
                tot += t
                own += o
            audit[label] = {"threshold_rows": thr, "total_routed_rows": tot, "own_rows": own,
                            "own_frac": (own / tot if tot else 0.0),
                            "pass": bool(tot and own / tot >= a.target_frac), "per_layer": per_layer}
        audit["counts_source"] = counts_src
    else:
        audit["counts_source"] = None
        audit["own_frac"] = 0.0
        audit["pass"] = False
        audit["note"] = ("pooled-only dumps (engine ActDump has no per-expert mode at this "
                         "revision): own-Gram coverage is 0% by construction and the >=95% "
                         "own-Gram audit cannot pass. Gate/up fitting uses the pooled Gram "
                         "(the Radiance production choice for gate_up); for an own-Gram "
                         "audit either supply --routing-counts or land the per-expert dump "
                         "extension specified in RUNBOOK.md.")
    (out / "coverage_audit.json").write_text(json.dumps(audit, indent=1) + "\n")

    lines = ["# Grams coverage audit", "",
             "- basis: %s" % a.basis,
             "- counts source: %s" % (counts_src or "none (pooled-only dumps)")]
    if counts_source_data:
        for label in ("fitter_4096", "quality_2048"):
            r = audit[label]
            lines.append("- %s: own-Gram routed-row fraction %.4f (%d/%d) -> %s" %
                         (label, r["own_frac"], r["own_rows"], r["total_routed_rows"],
                          "PASS" if r["pass"] else "FAIL"))
    else:
        lines += ["", "own-Gram coverage: 0% by construction (pooled-only dumps).", "",
                  audit["note"]]
    (out / "coverage_audit.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote %s (grams_meta.json, coverage_audit.json/.md%s)" %
          (out, ", per_expert_counts.json" if counts_source_data else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
