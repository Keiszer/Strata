#!/usr/bin/env python3
"""Runner for fmt_bench: nm symbol evidence + flocked harness run + aggregation.

Writes (next to this script):
  results-raw.jsonl     harness stdout verbatim (one JSON object per line)
  results-raw.json      same lines as a JSON array (raw reps, no aggregation)
  results-summary.json  per-shape medians, % of 643.3 GB/s, load/provisional flags
  results-symbols.json  nm -C evidence from build-hip artifacts + object sizes
"""
import json
import pathlib
import statistics
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[1]
LIVE = pathlib.Path("/var/home/aaltamirano/Documents/GitHub/strata-mxfp4-rdna")
B = LIVE / "build-hip"
SDK = LIVE / ".venv/lib/python3.15/site-packages/_rocm_sdk_devel"
LOCK = "/var/home/aaltamirano/strata-bench.lock"
PLE = "/run/media/system/BigDrive/Strata/models/coder-pruned-mxfp4/Qwen3.8-Flash-Next-Coder-pruned-MXFP4-00003-of-00006.gguf"
PEAK = 643.3


def nm_evidence():
    pats = [
        "launch_gu<39>", "launch_down<39>", "native_gu_kernel<39>", "native_down_kernel<39>",
        "native_gu_multi_kernel", "native_down_multi_kernel", "swiglu_q8_1_entries_kernel",
        "mmvq_kernel<8>", "native_q8_0_mmvq", "native_mmvq(", "small_mmvq",
        "bf16_f32_mmvf_kernel<256>", "bf16_gemv_fp32_mmvf", "k_gemv_f32",
        "PleTable::gather_batch", "ple_iq4nl_dequant",
    ]
    out = {"artifacts": {}, "objects": {}}
    for name in ["strata", "libstrata_kernels.a", "libstrata_qwen35.a"]:
        f = B / name
        lines = subprocess.run(["nm", "-C", str(f)], capture_output=True, text=True).stdout.splitlines()
        hits = {}
        for p in pats:
            sel = [l.strip()[:220] for l in lines if p in l]
            # keep kernel/data symbols and __device_stub__ lines, drop pure guard/u lines noise cap
            sel = [s for s in sel if "guard variable" not in s][:6]
            if sel:
                hits[p] = sel
        out["artifacts"][name] = {"bytes": f.stat().st_size, "symbols": hits}
    for rel in ["CMakeFiles/strata_kernels.dir/src/kernels/cuda/iq_kernels.cu.o",
                "CMakeFiles/strata_kernels.dir/src/kernels/cuda/native_mmvq.cu.o",
                "CMakeFiles/strata_kernels.dir/src/kernels/cuda/native_bf16.cu.o",
                "CMakeFiles/strata_prefill.dir/src/prefill/mxfp4_folded.cu.o",
                "CMakeFiles/strata_kernels.dir/src/kernels/ngram.cpp.o"]:
        f = B / rel
        if f.exists():
            lines = subprocess.run(["nm", "-C", str(f)], capture_output=True, text=True).stdout.splitlines()
            folded = [l.strip()[:200] for l in lines if "folded" in l.lower()]
            kern = [l for l in folded if "kernel" in l.lower() or "__device_stub__" in l]
            out["objects"][rel] = {"bytes": f.stat().st_size, "folded_kernel_symbols": len(kern),
                                    "folded_any_symbols": len(folded)}
    # verbatim check: k_gemv_f32 text in harness vs q36_engine.cu:210-223
    def norm(s):
        return " ".join(s.split())
    q36 = (WT / "src/qwen35/q36_engine.cu").read_text(errors="ignore").splitlines()[209:223]
    mine = (HERE / "fmt_bench.cu").read_text(errors="ignore").splitlines()
    start = next(i for i, l in enumerate(mine) if l.startswith("__global__ void k_gemv_f32"))
    mine_fn = mine[start:start + 14]
    out["k_gemv_f32_verbatim_whitespace_normalized"] = norm("\n".join(q36)) == norm("\n".join(mine_fn))
    out["k_gemv_f32_q36_lines"] = [l.strip()[:160] for l in q36]
    return out


def main():
    quick = "--quick" in sys.argv
    suffix = "quick" if quick else f"full-{time.strftime('%Y%m%d-%H%M%S')}"
    sym = nm_evidence()
    (HERE / "results-symbols.json").write_text(json.dumps(sym, indent=1))
    print(f"symbols: launch_gu<39> in strata = {len(sym['artifacts']['strata']['symbols'].get('launch_gu<39>', []))}, "
          f"folded obj bytes = {sym['objects'].get('CMakeFiles/strata_prefill.dir/src/prefill/mxfp4_folded.cu.o', {}).get('bytes')}, "
          f"k_gemv_f32 verbatim = {sym['k_gemv_f32_verbatim_whitespace_normalized']}", flush=True)

    ld = f"{SDK}/lib:{LIVE}/.venv/lib/python3.15/site-packages/_rocm_sdk_libraries_gfx120X_all/lib"
    args = ["flock", "-w", "3600", LOCK, "env", "-i", "PATH=/usr/bin:/bin", f"HOME=/var/home/aaltamirano",
            f"LD_LIBRARY_PATH={ld}", str(HERE / "fmt_bench")]
    if quick:
        args.append("--quick")
    args += ["--ple", PLE]
    print("running:", " ".join(args), flush=True)
    t0 = time.time()
    r = subprocess.run(args, capture_output=True, text=True)
    (HERE / f"run-{suffix}.log").write_text(r.stderr)
    print(f"harness rc={r.returncode} in {time.time()-t0:.1f}s; log tail:\n", "\n".join(r.stderr.splitlines()[-5:]), flush=True)
    if r.returncode != 0:
        (HERE / "results-raw.jsonl").write_text(r.stdout)
        print("HARNESS FAILED - see log", flush=True)
        return r.returncode

    lines = [l for l in r.stdout.splitlines() if l.strip()]
    (HERE / "results-raw.jsonl").write_text("\n".join(lines) + "\n")
    rows = [json.loads(l) for l in lines]
    (HERE / "results-raw.json").write_text(json.dumps(rows, indent=1))

    control = [x["rep_gbs"] for x in rows if x["type"] == "control_rep"]
    checks = [x for x in rows if x["type"] == "check"]
    info = next((x for x in rows if x["type"] == "info"), {})
    shapes = {}
    for x in rows:
        if x["type"] != "rep":
            continue
        s = shapes.setdefault(x["shape"], {"reps": []})
        s["reps"].append(x)
    summary = {"peak_denominator_gbs": PEAK, "device": info, "control_gbs_reps": control,
               "control_median_gbs": statistics.median(control) if control else None,
               "control_valid": bool(control) and statistics.median(control) >= 600.0,
               "checks": checks, "shapes": {}}
    for name, s in sorted(shapes.items()):
        reps = s["reps"]
        gbs = [r["gbs"] for r in reps]
        us = [r["us_per_call"] for r in reps]
        loads = [r["load_before"] for r in reps] + [r["load_after"] for r in reps]
        med = statistics.median(gbs)
        entry = {
            "median_gbs": med,
            "pct_of_643_3": 100.0 * med / PEAK,
            "median_us_per_call": statistics.median(us),
            "bytes_per_call": reps[0]["bytes_per_call"],
            "T": reps[0]["T"],
            "method": reps[0]["method"],
            "kernel": reps[0]["kernel"],
            "grid": reps[0]["grid"],
            "entry": reps[0]["entry"],
            "n_reps": len(reps),
            "gbs_reps": gbs,
            "us_reps": us,
            "load_max": max(loads),
            "provisional": max(loads) > 4,
        }
        if "page_bytes_per_call" in reps[0]:
            entry["page_bytes_per_call"] = reps[0]["page_bytes_per_call"]
            entry["median_gbs_page"] = statistics.median([r["gbs_page"] for r in reps])
        summary["shapes"][name] = entry
        print(f"{name}: {med:.3f} GB/s ({entry['pct_of_643_3']:.2f}% of 643.3) us={entry['median_us_per_call']:.3f} "
              f"load_max={entry['load_max']:.2f} provisional={entry['provisional']} method={entry['method']}", flush=True)
    (HERE / "results-summary.json").write_text(json.dumps(summary, indent=1))
    print(f"control median {summary['control_median_gbs']} valid={summary['control_valid']}; wrote results-summary.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
