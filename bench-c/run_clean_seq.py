#!/usr/bin/env python3
"""Task C CLEAN dataset: load-gated, per-arm flock.

seq mode (no lock held while waiting for quiet):
  for arm in p0, r1, r1w, r2:
     wait until load1m < 3.0 (checked every 15s, NO flock held)
     flock -w 3600 lock -c "python3 run_clean_seq.py --worker --arm <arm>"
worker mode (runs only under flock): one engine arm, load1m recorded per probe,
log offset captured before each measured probe, results-clean.json merged per rep.
Protocols: cold arms (p0/r1/r2) = 1 discarded code warmup + 3 reps/prompt;
warm arm (r1w) = per-prompt discarded warm + 3 reps/prompt.
"""
import argparse, json, os, re, resource, shutil, signal, subprocess, sys, time, urllib.request, uuid
from pathlib import Path

WT = Path("/var/home/aaltamirano/Documents/GitHub/wt-opt-c")
LIVE = Path("/var/home/aaltamirano/Documents/GitHub/strata-mxfp4-rdna")
BENCH = WT / "bench-c"; RUN = BENCH / "run"; LOGS = BENCH / "logs"; CFGS = BENCH / "configs"
PORT = 18082; BASE_URL = f"http://127.0.0.1:{PORT}"
MODEL = "qwen3.8-flash-next-coder-pruned-mxfp4-dflash2-pinned"
PY = str(LIVE / ".venv/bin/python")
LOCK = "/var/home/aaltamirano/strata-bench.lock"
OUT = BENCH / "results-clean.json"
for d in (RUN, LOGS, CFGS): d.mkdir(parents=True, exist_ok=True)
try: resource.setrlimit(resource.RLIMIT_MEMLOCK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
except Exception as e: print(f"ulimit -l: {e}", flush=True)
BASE = json.load(open(LIVE / "configs/coder-pruned-mxfp4-mtp-pinned.json"))
PRISTINE = BENCH / "profile-pristine.bin"; PROFILE = RUN / "profile.bin"
if not PRISTINE.exists(): shutil.copyfile(LIVE / "data/expert-profile-coder.bin", PRISTINE)
PROMPTS = {
    "code": "Write a Python LRU cache implementation with get and put, with full docstrings and comments.:",
    "markdown": "Write a markdown report on cache replacement policies with headings, a table comparing LRU, LFU and ARC, and bullet-point conclusions.:",
    "prose": "Write a short prose essay of several paragraphs about how CPU caches evolved over the last three decades.:",
}
DEC_RE = re.compile(r"(\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = adapt wait ([\d.]+) \+ verify [\d.]+ \(GPU-reach wait ([\d.]+) \+ per-layer host ([\d.]+).*?CPU experts ([\d.]+) \(([\d.]+) entries\), VRAM hits ([\d.]+), PCIe ([\d.]+)")
ACC_RE = re.compile(r"drafts accepted (\d+) of (\d+)")

def load1m(): return round(os.getloadavg()[0], 2)
def setflag(a, flag, *vals):
    while flag in a:
        i = a.index(flag); del a[i:i+1+len(vals)]
    a.extend([flag, *vals])
def save_all(results): json.dump(results, open(OUT, "w"), indent=1)
def load_all():
    try: return json.load(open(OUT))
    except Exception: return {}

def probe(text, max_tokens=512):
    body = {"model": MODEL, "messages": [{"role": "user", "content": "Nonce " + str(uuid.uuid4()) + ". " + text}], "max_tokens": max_tokens}
    for k in ("temperature", "top_p", "top_k"):
        if k in BASE.get("sampling", {}): body[k] = BASE["sampling"][k]
    req = urllib.request.Request(BASE_URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); l0 = load1m()
    with urllib.request.urlopen(req, timeout=600) as r: d = json.load(r)
    t = d.get("timings", {})
    return {"wall_s": round(time.time()-t0, 2), "load1m_at_start": l0, "load1m_at_end": load1m(),
            "tps": t.get("predicted_per_second"), "predicted_n": t.get("predicted_n"),
            "prompt_n": t.get("prompt_n"), "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted")}

def probe_retry(text):
    try: return probe(text)
    except Exception as e:
        print(f"  probe error ({e}); retrying once after 15s", flush=True); time.sleep(15)
        r = probe(text); r["retried"] = True; return r

def wait_ready(proc, timeout=900):
    t0 = time.time()
    while time.time()-t0 < timeout:
        if proc.poll() is not None: return False
        try:
            with urllib.request.urlopen(BASE_URL + "/v1/models", timeout=5) as r:
                if b"coder-pruned" in r.read(): return True
        except Exception: pass
        time.sleep(5)
    return False

def worker(arm):
    cfg = json.loads(json.dumps(BASE)); a = cfg["args"]
    if arm in ("r1", "r1w"): setflag(a, "--spec", "8")
    else: setflag(a, "--spec", "5")
    setflag(a, "--draft-conf", "0.5"); setflag(a, "--suffix-draft", "5"); setflag(a, "--spec-min-p", "0.7")
    if arm == "r2": setflag(a, "--lookup-max-t", "8")
    setflag(a, "--expert-profile", str(PROFILE)); setflag(a, "--expert-profile-save", str(PROFILE))
    cfg["cwd"] = str(RUN); cfg["log"] = str(LOGS / f"clean-{arm}.log"); cfg["port"] = PORT
    cfgp = CFGS / f"clean-{arm}.json"; json.dump(cfg, open(cfgp, "w"), indent=1)
    shutil.copyfile(PRISTINE, PROFILE)
    logpath = LOGS / f"clean-{arm}.log"
    if logpath.exists(): logpath.unlink()
    env = dict(os.environ, STRATA_MXFP4_FP8="1", STRATA_MXFP4_FOLDED="0")
    proc = subprocess.Popen([PY, "-m", "serve.server", "--engine", "strata", "--config", str(cfgp),
                             "--port", str(PORT), "--host", "127.0.0.1"], cwd=str(WT), env=env,
                            start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    result = {"arm": arm, "ok": False, "runs": [], "warms": [], "load_before_arm": None, "load_after_arm": None}
    def save():
        allr = load_all(); allr[arm] = result; save_all(allr)
    try:
        if not wait_ready(proc):
            result["error"] = f"failed exit={proc.poll()}"; print(f"{arm}: FAILED exit={proc.poll()}", flush=True); save(); return result
        time.sleep(3)
        result["load_before_arm"] = [round(x, 2) for x in os.getloadavg()]
        def measured(pname, ptext, rep):
            off = logpath.stat().st_size if logpath.exists() else 0
            try: r = probe_retry(ptext)
            except Exception as e: r = {"error": repr(e)[:300], "load1m_at_start": load1m()}
            dec = acc = None
            for _ in range(24):
                try: new = logpath.open(errors="ignore").read()[off:]
                except Exception: new = ""
                m = DEC_RE.search(new); am = ACC_RE.search(new)
                if m and am:
                    g = m.groups()
                    dec = {"windows": int(g[0]), "avgT": float(g[1]), "tokwin": float(g[2]), "mswin": float(g[3]),
                           "adaptwait": float(g[4]), "gpuwait": float(g[5]), "host": float(g[6]), "cpuexp": float(g[7]),
                           "entries": float(g[8]), "hits": float(g[9]), "pcie": float(g[10])}
                    acc = {"accepted": int(am.group(1)), "of": int(am.group(2)), "pct": round(100.0*int(am.group(1))/max(1, int(am.group(2))), 1)}
                    break
                time.sleep(0.5)
            r.update({"prompt": pname, "rep": rep, "decode": dec, "acc_log": acc})
            result["runs"].append(r); save()
            print(f"{arm} {pname}#{rep}: tps={r.get('tps')} load={r.get('load1m_at_start')} acc={acc} tokwin={dec and dec.get('tokwin')} mswin={dec and dec.get('mswin')} gpuwait={dec and dec.get('gpuwait')} host={dec and dec.get('host')}", flush=True)
        def warm(pname, ptext):
            try:
                w = probe_retry(ptext); result["warms"].append({"prompt": pname, **w}); save()
                print(f"{arm} {pname} WARM(discarded): tps={w.get('tps')} wall={w.get('wall_s')} load={w.get('load1m_at_start')}", flush=True)
            except Exception as e: print(f"{arm} {pname} warm error: {e}", flush=True)
        if arm == "r1w":
            for pname, ptext in PROMPTS.items():
                warm(pname, ptext)
                for rep in range(1, 4): measured(pname, ptext, rep)
        else:
            warm("code", PROMPTS["code"])
            for pname, ptext in PROMPTS.items():
                for rep in range(1, 4): measured(pname, ptext, rep)
        result["ok"] = True
    finally:
        result["load_after_arm"] = [round(x, 2) for x in os.getloadavg()]
        try: os.killpg(proc.pid, signal.SIGTERM)
        except Exception: pass
        time.sleep(5)
        try: os.killpg(proc.pid, signal.SIGKILL)
        except Exception: pass
        time.sleep(2)
        try:
            txt = logpath.read_text(errors="ignore") if logpath.exists() else ""
            result["audit"] = {k: txt.count(k) for k in ("draft rows out of range", "no VRAM for the", "WARNING", "is off", "--lookup-max-t", "windows capped")}
            result["audit_lines"] = [l[:250] for l in txt.splitlines() if any(k in l for k in ("draft rows out of range", "no VRAM for the", "WARNING", "is off", "windows capped"))][:20]
            result["startup_excerpt"] = [l[:250] for l in txt.splitlines() if any(k in l for k in ("slot sessions", "free", "expert cache", "window", "WARNING", "lookup", "capped", "is off", "READY"))][:40]
        except Exception as e: result["audit_error"] = repr(e)
        save()
    print(f"=== {arm} worker done ok={result.get('ok')} load_before={result.get('load_before_arm')} load_after={result.get('load_after_arm')} ===", flush=True)
    return result

def wait_quiet(arm):
    # GO NOW (orchestrator, clean window open): do not wait for an ideal box.
    # Record load and proceed; probes starting at load>6 are marked provisional in analysis.
    l1, l5, l15 = os.getloadavg()
    print(f"[{arm}] GO NOW load1m={l1:.2f} (5m {l5:.2f}, 15m {l15:.2f}) - proceeding, no ideal-box wait", flush=True)
    return

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--worker", action="store_true"); ap.add_argument("--arm", default="p0")
    args = ap.parse_args()
    if args.worker:
        worker(args.arm); return
    for arm in ["p0", "r1", "r1w", "r2"]:
        wait_quiet(arm)
        cmd = f"cd {WT} && python3 {BENCH}/run_clean_seq.py --worker --arm {arm}"
        print(f"[{arm}] taking flock per-arm: {cmd}", flush=True)
        rc = subprocess.run(["flock", "-w", "3600", LOCK, "-c", cmd]).returncode
        print(f"[{arm}] flock released rc={rc} load={load1m()}", flush=True)
    print("CLEAN_SEQ DONE", flush=True)

if __name__ == "__main__":
    main()
