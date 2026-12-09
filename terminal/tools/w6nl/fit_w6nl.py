"""fit_w6nl.py - Strata w6nl pilot fitter: ladder refit + GPTQ static-group fit.

Two jobs, per the frozen pilot contract (RUNBOOK.md):

  1. Ladder refit (--ladder refit, default): pool FWHT128-rotated,
     group-of-64 amax-normalised gate/up weights across the pilot layers
     {8,12,16,20,24,28,32,36} of BF16 Unbound, then Lloyd (32 centres) +
     constrained DP onto the E4M3 grid - the procedure of Radiance's
     tools/fit_w6nl.py (Apache-2.0; see w6nl_common.py header), adapted:
     upstream sampled Flash-Next *down* rows, we pool Unbound *gate/up*
     rows (the pilot quantises gate/up only), fit/held-out split is by
     expert (e % 4 == 3 held out) instead of by layer.
     Output: w6nl_ladder.bin (64 x f32 LE).

  2. Per-layer fit: static rule=search E4M3 scales per (row, group64)
     (w6nl_common.search_scales, candidates judged as stored), then GPTQ
     (column-wise, blocks of 128, Hessian damped 1% of mean diagonal)
     with the scales held fixed; CD off for slice 1 (Radiance measured a
     wash for w6).  Hessian = pooled rotated-domain gate/up Gram per
     layer (grams_convert.py output), or a per-expert Gram where the
     calibration dump has >= --min-own-rows routed rows for that expert.
     Quantises ONLY gate/up of the pilot layers; down is not touched
     here (pack_w6nl_pilot.py copies production down blobs).

Outputs per layer: w6_blocks_L<l>.bin = for each expert in order:
[gate block (N rows x w6_row_bytes(K))][up block], row = [u6 codes|E4M3
scales]; metrics_L<l>.json (weight MSE, in-sample H-weighted error);
fit_summary.json in the blocks dir.

    python3 fit_w6nl.py --bf16-dir work-w6nl/bf16-unbound \
        --grams-dir work-w6nl/grams --out work-w6nl/blocks \
        --ladder-out work-w6nl/blocks/w6nl_ladder.bin
    python3 fit_w6nl.py --bf16-dir ... --ladder-in w6nl_ladder.bin --rtn ...  (no Grams)

Deterministic: fixed seed, no parallelism-dependent reductions in the
quantiser itself.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w6nl_common as C  # noqa: E402


# ------------------------------------------------------------ ladder fit ---
def hist_of(values_abs_norm: np.ndarray, bins: int = 4096) -> np.ndarray:
    idx = np.minimum((values_abs_norm * bins).astype(np.int32), bins - 1)
    return np.bincount(idx.ravel(), minlength=bins).astype(np.float64)


def _lloyd(hist, iters=2500, tol=1e-9):
    x = (np.arange(len(hist)) + 0.5) / len(hist)
    centers = np.linspace(0.01, 0.99, 32)
    for _ in range(iters):
        i = np.searchsorted((centers[1:] + centers[:-1]) / 2, x)
        counts = np.bincount(i, weights=hist, minlength=32)
        sums = np.bincount(i, weights=hist * x, minlength=32)
        new = np.divide(sums, counts, out=centers.copy(), where=counts > 0)
        if np.max(np.abs(new - centers)) < tol:
            centers = new
            break
        centers = new
    i = np.searchsorted((centers[1:] + centers[:-1]) / 2, x)
    counts = np.bincount(i, weights=hist, minlength=32)
    return centers, counts


def _hist_mse(hist, mags, scale) -> float:
    x = (np.arange(len(hist)) + 0.5) / len(hist)
    u = np.asarray(mags, dtype=np.float64) / scale
    i = np.searchsorted((u[1:] + u[:-1]) / 2, x)
    return float(np.sum(hist * (x - u[i]) ** 2) / hist.sum())


def _dp_mags(centers, counts, scale, vals):
    """32 strictly increasing E4M3 magnitudes minimising count-weighted
    squared error to the Lloyd centres at this scale; the outermost
    magnitude is forced into [0.98, 1.02] * scale (upstream rule)."""
    cost = counts[:, None] * (centers[:, None] - vals[None, :] / scale) ** 2
    nv = len(vals)
    dp = cost[0].copy()
    parents = []
    for j in range(1, 32):
        best_idx = np.full(nv, -1, dtype=np.int32)
        best_val = np.full(nv, np.inf)
        run_i, run_v = -1, np.inf
        # cummin over u < v
        for v in range(nv):
            best_idx[v] = run_i
            best_val[v] = run_v
            if dp[v] < run_v:
                run_v, run_i = dp[v], v
        parents.append(best_idx)
        dp = cost[j] + best_val
    elig = np.where((vals >= 0.98 * scale) & (vals <= 1.02 * scale), dp, np.inf)
    z = int(np.argmin(elig))
    if not np.isfinite(elig[z]):
        return None
    chosen = [z]
    for parent in reversed(parents):
        z = int(parent[z])
        if z < 0:
            return None
        chosen.append(z)
    return vals[np.array(chosen[::-1])]


def fit_ladder(hist) -> tuple[np.ndarray, float, float]:
    """(magnitudes[32], scale, fit-split normalized MSE)."""
    centers, counts = _lloyd(hist)
    vals = C.E4M3_POS[1:0x7F]                      # bytes 1..126
    best = None
    for scale in np.arange(20.0, 80.01, 0.5):
        mags = _dp_mags(centers, counts, float(scale), vals)
        if mags is None:
            continue
        err = _hist_mse(hist, mags, float(scale))
        if best is None or err < best[2]:
            best = (mags, float(scale), err)
    if best is None:
        raise RuntimeError("ladder DP found no candidate")
    return best


def find_expert_tensor(index: dict, layer: int, role: str):
    """(name, fused) for a layer's expert gate/up/down in a HF index.

   role in {gate, up, down}; fused=True if the tensor is a combined
    gate_up_proj [E, 2N, K] (gate first half - verify on the inventory).
    Raises with the candidate list if ambiguous/absent (no guessing)."""
    pat = re.compile(r"layers\.%d\.mlp\.experts\.(\w+)$" % layer)
    hits = [(n, pat.search(n).group(1)) for n in index if pat.search(n)]
    if role in ("gate", "up"):
        fused = [n for n, k in hits if "gate_up" in k or k == "gate_up_proj"]
        sep = [n for n, k in hits if k == "%s_proj" % role]
        if sep and not fused:
            return sep[0], False
        if fused and not sep:
            return fused[0], True
        if sep and fused:
            raise ValueError("layer %d: both %s and fused gate_up present: %s / %s" % (layer, sep, fused, sep))
    else:
        sep = [n for n, k in hits if k == "down_proj"]
        if sep:
            return sep[0], False
    raise ValueError("layer %d role %s: expert tensors found: %s" % (layer, role, [n for n, _ in hits]))


class BF16Experts:
    """Streaming expert-tensor reader over a reconstructed HF directory."""

    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.index = C.load_index(self.root)
        self.files = {}

    def _file(self, shard):
        if shard not in self.files:
            self.files[shard] = C.SafetensorsFile(self.root / shard)
        return self.files[shard]

    def tensor_f32(self, layer, role):
        name, fused = find_expert_tensor(self.index, layer, role)
        a = self._file(self.index[name]).f32(name)
        if a.ndim != 3:
            raise ValueError("%s: expected [E, N, K], got %s" % (name, a.shape))
        if fused:
            E, N2, K = a.shape
            if N2 % 2:
                raise ValueError("%s: fused rows %d not even" % (name, N2))
            a = a[:, : N2 // 2] if role == "gate" else a[:, N2 // 2:]
        return a


def collect_ladder_hists(bf16: BF16Experts, layers, seed, max_experts=None):
    """4096-bin histograms of |FWHT128(gate/up)| / group64-amax, split by
    expert id (e % 4 == 3 -> held-out).  Returns (fit_hist, held_hist, counts)."""
    bins = 4096
    h_fit = np.zeros(bins)
    h_held = np.zeros(bins)
    rng = np.random.default_rng(seed)
    total = 0
    for L in layers:
        for role in ("gate", "up"):
            W = bf16.tensor_f32(L, role)                    # [E, N, K]
            E, N, K = W.shape
            experts = np.arange(E)
            if max_experts and E > max_experts:
                experts = np.sort(rng.choice(E, size=max_experts, replace=False))
            for e0 in range(0, len(experts), 32):
                es = experts[e0:e0 + 32]
                chunk = W[es]                                # [e, N, K]
                Wr = C.fwht128_rows(chunk)
                g = Wr.reshape(len(es), N * K // C.GROUP, C.GROUP)
                amax = np.max(np.abs(g), axis=2, keepdims=True)
                norm = np.abs(g) / np.maximum(amax, 1e-30)
                for i, e in enumerate(es):
                    h = hist_of(norm[i].ravel(), bins)
                    if e % 4 == 3:
                        h_held += h
                    else:
                        h_fit += h
                    total += norm[i].size
            del W
        print("ladder sample: layer %d done (%d weights so far)" % (L, total), flush=True)
    return h_fit, h_held, total


# ------------------------------------------------------------------ GPTQ ---
def gptq_factor(H: np.ndarray, damping: float = 0.01):
    """Upper-triangular U with U^T U = (H + damping*mean(diag H) I)^-1,
    computed in float64; damping escalates x10 (loudly) if the Cholesky
    fails.  Returns (U f32, damping_used)."""
    H = np.asarray(H, dtype=np.float64)
    H = (H + H.T) / 2
    d0 = damping * float(np.mean(np.diag(H)))
    if not np.isfinite(d0) or d0 <= 0:
        raise ValueError("Hessian has no positive mean diagonal (empty/corrupt Gram?)")
    damp = d0
    for _ in range(6):
        Hd = H.copy()
        Hd[np.diag_indices_from(Hd)] += damp
        try:
            Hinv = np.linalg.inv(Hd)
            Hinv = (Hinv + Hinv.T) / 2
            return np.linalg.cholesky(Hinv).T.astype(np.float32), damp / float(np.mean(np.diag(H)))
        except np.linalg.LinAlgError:
            damp *= 10
    raise np.linalg.LinAlgError("GPTQ factorisation failed even at damping %g" % damp)


def gptq_codes(Wr: np.ndarray, mags: np.ndarray, s_eff: np.ndarray, U: np.ndarray,
               block: int = 128) -> np.ndarray:
    """GPTQ with STATIC scales: Wr [R, K] rotated-domain rows, s_eff
    [R, K/64] stored scales (from search_scales), U from gptq_factor.
    Returns codes [R, K] uint8.  Column-block GPTQ (Frantar et al.),
    block-end error feedback in one matmul - cf. in-tree blockldl.py's
    harness conventions."""
    R, K = Wr.shape
    codes = np.empty((R, K), dtype=np.uint8)
    Wc = np.ascontiguousarray(Wr, dtype=np.float32).copy()
    for b0 in range(0, K, block):
        b1 = min(b0 + block, K)
        Err = np.empty((R, b1 - b0), dtype=np.float32)
        for i in range(b0, b1):
            w = Wc[:, i]
            s = s_eff[:, i // C.GROUP]
            code, lvl = C.nearest_code(w / s, mags)
            codes[:, i] = code
            err = (w - lvl * s) / U[i, i]
            Err[:, i - b0] = err
            if i + 1 < b1:
                Wc[:, i + 1:b1] -= err[:, None] * U[i, i + 1:b1][None, :]
        if b1 < K:
            Wc[:, b1:] -= Err @ U[b0:b1, b1:]
    return codes


def h_error_energy(E_rot: np.ndarray, H: np.ndarray) -> float:
    """tr(E H E^T) accumulated in float64 over row chunks."""
    tot = 0.0
    for i in range(0, E_rot.shape[0], 4096):
        c = E_rot[i:i + 4096].astype(np.float64)
        tot += float(np.sum((c @ H) * c))
    return tot


# ------------------------------------------------------------------- fit ---
def fit_projection(W: np.ndarray, mags, U=None, chunk_rows=8192):
    """W [E, N, K] unrotated f32 -> (blocks bytes per expert list, metrics).

    Scales are fit per chunk by rule=search (static), then codes by GPTQ
    (U given) or RTN (U None).  Returns (packed [E, 2-blocks...] handled by
    caller: this returns per-expert row-block bytes [E, N, row_bytes])."""
    E, N, K = W.shape
    rb = C.w6_row_bytes(K)
    out = np.empty((E, N, rb), dtype=np.uint8)
    w_sse = w_ref = 0.0
    h_num = h_den = 0.0
    for e0 in range(0, E, 16):
        e1 = min(e0 + 16, E)
        Wr = C.fwht128_rows(W[e0:e1]).reshape(-1, K)
        codes_all = np.empty(Wr.shape, dtype=np.uint8)
        q_all = np.empty((Wr.shape[0], K // C.GROUP), dtype=np.uint8)
        s_all = np.empty((Wr.shape[0], K // C.GROUP), dtype=np.float32)
        for r0 in range(0, Wr.shape[0], chunk_rows):
            r1 = min(r0 + chunk_rows, Wr.shape[0])
            q, s_eff, _ = C.search_scales(Wr[r0:r1], mags)
            q_all[r0:r1] = q
            s_all[r0:r1] = s_eff
            codes_all[r0:r1] = gptq_codes(Wr[r0:r1], mags, s_eff, U) if U is not None else \
                C.nearest_code(Wr[r0:r1] / np.repeat(s_eff, C.GROUP, axis=1), mags)[0]
        deq_rot = C.dequant_rot(codes_all, q_all, mags)
        chunk = pack_rows(codes_all, q_all, e1 - e0, N, K)
        out[e0:e1] = chunk.reshape(e1 - e0, N, rb)
        Wq = C.ifwht128_rows(deq_rot).reshape(e1 - e0, N, K)
        Wref = W[e0:e1]
        w_sse += float(np.sum((Wq - Wref).astype(np.float64) ** 2))
        w_ref += float(np.sum(Wref.astype(np.float64) ** 2))
    metrics = {"weight_rel_mse": w_sse / max(w_ref, 1e-300)}
    return out, metrics


def pack_rows(codes, qbytes, E, N, K):
    return C.pack_row_block(codes, qbytes)


def layer_metrics_h(W, blocks, mags, H):
    """In-sample H-weighted relative error energy for one projection."""
    E, N, K = W.shape
    num = den = 0.0
    for e in range(E):
        codes, q = C.split_row_block(blocks[e], K)
        deq_rot = C.dequant_rot(codes, q, mags)
        Wr = C.fwht128_rows(W[e])
        num += h_error_energy(Wr - deq_rot, H)
        den += h_error_energy(Wr, H)
    return num / max(den, 1e-300)


def load_gram(grams_dir, layer, expert=None):
    """Pooled gram_L<l>_gu.npy, or per-expert gram_L<l>_gu_e<e>.npy if the
    expert file exists.  Returns (H f32, own bool, path)."""
    grams_dir = pathlib.Path(grams_dir)
    if expert is not None:
        p = grams_dir / ("gram_L%d_gu_e%d.npy" % (layer, expert))
        if p.is_file():
            return np.load(p).astype(np.float32), True, p
    p = grams_dir / ("gram_L%d_gu.npy" % layer)
    if not p.is_file():
        raise FileNotFoundError("no Gram for layer %d (looked for %s)" % (layer, p))
    return np.load(p).astype(np.float32), False, p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bf16-dir", required=True, help="reconstructed BF16 Unbound (index.json layout)")
    ap.add_argument("--out", required=True, help="blocks output dir")
    ap.add_argument("--grams-dir", help="grams_convert.py output (omit with --rtn)")
    ap.add_argument("--per-expert-counts", help="per_expert_counts.json from grams_convert (own-Gram selection)")
    ap.add_argument("--min-own-rows", type=int, default=4096)
    ap.add_argument("--ladder-out", help="refit and write w6nl_ladder.bin here")
    ap.add_argument("--ladder-in", help="use this ladder instead of refitting")
    ap.add_argument("--ladder", choices=("refit", "published"), default="refit")
    ap.add_argument("--ladder-max-experts", type=int, help="subsample experts/layer for the ladder histogram")
    ap.add_argument("--layers", default=",".join(map(str, C.PILOT_LAYERS)))
    ap.add_argument("--experts", help="expert subset, e.g. 0-15 or 3,7 (default all)")
    ap.add_argument("--rtn", action="store_true", help="RTN instead of GPTQ (no Grams needed)")
    ap.add_argument("--damping", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=C.DEFAULT_SEED)
    ap.add_argument("--resume", action="store_true", help="skip layers whose blocks+metrics already exist")
    ap.add_argument("--no-hmetrics", action="store_true", help="skip in-sample H-weighted metrics")
    a = ap.parse_args()
    if a.rtn and a.grams_dir:
        print("warning: --rtn with --grams-dir: Grams used for metrics only", file=sys.stderr)
    if not a.rtn and not a.grams_dir:
        ap.error("GPTQ needs --grams-dir (or pass --rtn)")

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    layers = [int(x) for x in a.layers.split(",") if x.strip()]
    bf16 = BF16Experts(a.bf16_dir)

    if a.ladder_in:
        mags = C.load_ladder(a.ladder_in)
        ladder_info = {"source": a.ladder_in}
    elif a.ladder == "published":
        mags = C.PUBLISHED_MAGS.copy()
        ladder_info = {"source": "published-radiance-table"}
    else:
        t0 = time.time()
        h_fit, h_held, n = collect_ladder_hists(bf16, layers, a.seed, a.ladder_max_experts)
        mags, scale, err = fit_ladder(h_fit)
        held = min((_hist_mse(h_held, mags, s) for s in np.arange(20.0, 80.01, 0.1)), default=float("nan"))
        ladder_info = {"source": "refit", "scale": scale, "fit_mse": err,
                       "heldout_mse_best_scale": held, "sampled_weights": int(n),
                       "seconds": round(time.time() - t0, 1)}
        print("ladder refit: scale %.1f fit MSE %.3g held-out %.3g  %s" %
              (scale, err, held, ", ".join("%.4g" % v for v in mags)), flush=True)
    if a.ladder_out:
        C.save_ladder(a.ladder_out, mags)
        print("wrote %s" % a.ladder_out)
    (out / "ladder_info.json").write_text(json.dumps(
        {**ladder_info, "mags": [float(v) for v in mags]}, indent=1) + "\n")

    counts = json.loads(pathlib.Path(a.per_expert_counts).read_text()) if a.per_expert_counts else {}
    summary = {"layers": {}, "ladder": ladder_info, "rtn": bool(a.rtn)}
    for L in layers:
        blocks_path = out / ("w6_blocks_L%d.bin" % L)
        metrics_path = out / ("metrics_L%d.json" % L)
        if a.resume and not a.experts and blocks_path.is_file() and metrics_path.is_file():
            print("layer %d: resume-skip (blocks+metrics present)" % L, flush=True)
            summary["layers"][str(L)] = json.loads(metrics_path.read_text())
            continue
        t0 = time.time()
        lm = {"layer": L, "projections": {}}
        Hpool = Upool = None
        if a.grams_dir:
            Hpool, _, _ = load_gram(a.grams_dir, L)
        if a.grams_dir and not a.rtn:
            Upool, damp_used = gptq_factor(Hpool, a.damping)
            lm["damping_used"] = damp_used
        per_expert = {}
        all_blocks = {}
        blocks_shape = None
        for role in ("gate", "up"):
            Wfull = bf16.tensor_f32(L, role)
            E, N, K = Wfull.shape
            blocks_shape = (E, N, K)
            sel = np.arange(E)
            if a.experts:
                sel = np.empty(0, dtype=int)
                for tok in a.experts.split(","):
                    if "-" in tok:
                        lo, hi = tok.split("-")
                        sel = np.concatenate([sel, np.arange(int(lo), int(hi) + 1)])
                    else:
                        sel = np.append(sel, int(tok))
                sel = np.sort(sel)
            # own-Gram experts are fit one at a time with their own factor;
            # everyone else shares the pooled factor (possibly batched).
            own = [int(e) for e in sel
                   if a.grams_dir
                   and counts.get(str(L), {}).get(str(int(e)), 0) >= a.min_own_rows
                   and (pathlib.Path(a.grams_dir) / ("gram_L%d_gu_e%d.npy" % (L, int(e)))).is_file()]
            rest = [int(e) for e in sel if int(e) not in set(own)]
            role_blocks = {}
            role_metrics = {}
            if rest:
                Wsub = Wfull[rest]
                U = Upool if not a.rtn else None
                blk, met = fit_projection(Wsub, mags, U)
                for i, e in enumerate(rest):
                    role_blocks[e] = blk[i]
                role_metrics.update(met)
                if a.grams_dir and not a.no_hmetrics:
                    role_metrics["h_rel_err_in_sample"] = layer_metrics_h(Wsub, blk, mags, Hpool)
            for e in own:
                He, _, _ = load_gram(a.grams_dir, L, e)
                Ue, du = gptq_factor(He, a.damping)
                blk, met = fit_projection(Wfull[e:e + 1], mags, Ue)
                role_blocks[e] = blk[0]
                per_expert[str(e)] = {"damping_used": du}
                if a.grams_dir and not a.no_hmetrics:
                    met["h_rel_err_in_sample"] = layer_metrics_h(Wfull[e:e + 1], blk, mags, He)
                role_metrics.setdefault("own_expert_count", 0)
                role_metrics["own_expert_count"] += 1
            lm["projections"][role] = role_metrics
            all_blocks[role] = role_blocks
            del Wfull
        E = blocks_shape[0]
        sel = sorted(set(all_blocks.get("gate", {})) & set(all_blocks.get("up", {})))
        if a.experts:
            # subset fit (smoke runs): never let a partial file pose as canonical
            blocks_path = out / ("w6_blocks_L%d_subset.bin" % L)
            metrics_path = out / ("metrics_L%d_subset.json" % L)
            lm["subset_experts"] = a.experts
        elif len(sel) != E:
            raise RuntimeError("layer %d: only %d of %d experts were fit" % (L, len(sel), E))
        blob = np.concatenate(
            [np.stack([all_blocks["gate"][e] for e in sel]).reshape(len(sel), -1),
             np.stack([all_blocks["up"][e] for e in sel]).reshape(len(sel), -1)], axis=1)
        tmp = blocks_path.with_suffix(".bin.tmp")
        blob.tofile(tmp)
        tmp.replace(blocks_path)
        lm["seconds"] = round(time.time() - t0, 1)
        lm["own_experts"] = per_expert
        metrics_path.write_text(json.dumps(lm, indent=1) + "\n")
        summary["layers"][str(L)] = lm
        print("layer %d done in %.1f s (blocks %s, %.3g B)" % (L, lm["seconds"], blocks_path, blob.nbytes), flush=True)
    (out / "fit_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("fit complete: %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
