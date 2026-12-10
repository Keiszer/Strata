#!/usr/bin/env python3
"""Task C R1 warm repeat (orchestrator-approved): --spec 8, per-prompt discarded warmup
request, then 3 measured reps/prompt. Log offset captured BEFORE each measured probe
(fixes rep1 attribution). Config identical to r1_spec8 arm."""
import json, os, re, resource, shutil, signal, subprocess, time, urllib.request, uuid
from pathlib import Path

WT = Path("/var/home/aaltamirano/Documents/GitHub/wt-opt-c")
LIVE = Path("/var/home/aaltamirano/Documents/GitHub/strata-mxfp4-rdna")
BENCH = WT / "bench-c"; RUN = BENCH / "run"; LOGS = BENCH / "logs"; CFGS = BENCH / "configs"
PORT = 18082; BASE_URL = f"http://127.0.0.1:{PORT}"
MODEL = "qwen3.8-flash-next-coder-pruned-mxfp4-dflash2-pinned"
PY = str(LIVE / ".venv/bin/python")
for d in (RUN, LOGS, CFGS): d.mkdir(parents=True, exist_ok=True)
try: resource.setrlimit(resource.RLIMIT_MEMLOCK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
except Exception as e: print(f"ulimit -l: {e}", flush=True)
BASE = json.load(open(LIVE / "configs/coder-pruned-mxfp4-mtp-pinned.json"))
PRISTINE = BENCH / "profile-pristine.bin"; PROFILE = RUN / "profile.bin"
PROMPTS = {
    "code": "Write a Python LRU cache implementation with get and put, with full docstrings and comments.:",
    "markdown": "Write a markdown report on cache replacement policies with headings, a table comparing LRU, LFU and ARC, and bullet-point conclusions.:",
    "prose": "Write a short prose essay of several paragraphs about how CPU caches evolved over the last three decades.:",
}
DEC_RE = re.compile(r"(\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = adapt wait ([\d.]+) \+ verify [\d.]+ \(GPU-reach wait ([\d.]+) \+ per-layer host ([\d.]+).*?CPU experts ([\d.]+) \(([\d.]+) entries\), VRAM hits ([\d.]+), PCIe ([\d.]+)")
ACC_RE = re.compile(r"drafts accepted (\d+) of (\d+)")

def setflag(a, flag, *vals):
    while flag in a:
        i = a.index(flag); del a[i:i+1+len(vals)]
    a.extend([flag, *vals])

def probe(text, max_tokens=512):
    body = {"model": MODEL, "messages": [{"role": "user", "content": "Nonce " + str(uuid.uuid4()) + ". " + text}], "max_tokens": max_tokens}
    for k in ("temperature", "top_p", "top_k"):
        if k in BASE.get("sampling", {}): body[k] = BASE["sampling"][k]
    req = urllib.request.Request(BASE_URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    load1m = round(os.getloadavg()[0], 2)
    with urllib.request.urlopen(req, timeout=600) as r: d = json.load(r)
    t = d.get("timings", {})
    return {"wall_s": round(time.time()-t0, 2), "load1m_at_start": load1m, "tps": t.get("predicted_per_second"), "predicted_n": t.get("predicted_n"),
            "prompt_n": t.get("prompt_n"), "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted")}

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

def main():
    arm = "r1w_spec8_warm"
    cfg = json.loads(json.dumps(BASE)); a = cfg["args"]
    setflag(a, "--spec", "8"); setflag(a, "--expert-profile", str(PROFILE)); setflag(a, "--expert-profile-save", str(PROFILE))
    cfg["cwd"] = str(RUN); cfg["log"] = str(LOGS / f"{arm}.log"); cfg["port"] = PORT
    cfgp = CFGS / f"{arm}.json"; json.dump(cfg, open(cfgp, "w"), indent=1)
    shutil.copyfile(PRISTINE, PROFILE)
    logpath = LOGS / f"{arm}.log"
    if logpath.exists(): logpath.unlink()
    env = dict(os.environ, STRATA_MXFP4_FP8="1", STRATA_MXFP4_FOLDED="0")
    proc = subprocess.Popen([PY, "-m", "serve.server", "--engine", "strata", "--config", str(cfgp),
                             "--port", str(PORT), "--host", "127.0.0.1"], cwd=str(WT), env=env,
                            start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    result = {"arm": arm, "ok": False, "runs": [], "warms": []}
    try:
        if not wait_ready(proc):
            result["error"] = f"failed exit={proc.poll()}"; print(f"{arm}: FAILED exit={proc.poll()}", flush=True); return result
        time.sleep(3)
        result["load_before_arm"] = [round(x, 2) for x in os.getloadavg()]
        for pname, ptext in PROMPTS.items():
            try:
                w = probe(ptext); result["warms"].append({"prompt": pname, **w})
                print(f"{arm} {pname} WARM(discarded): tps={w.get('tps')} wall={w.get('wall_s')} draft={w.get('draft_accepted')}/{w.get('draft_n')}", flush=True)
            except Exception as e:
                print(f"{arm} {pname} warm error: {e}", flush=True)
            for rep in range(1, 4):
                off = logpath.stat().st_size if logpath.exists() else 0
                try: r = probe(ptext)
                except Exception as e: r = {"error": repr(e)[:300]}
                dec = acc = None
                for _ in range(20):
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
                result["runs"].append(r)
                print(f"{arm} {pname}#{rep}: tps={r.get('tps')} acc={acc} tokwin={dec and dec.get('tokwin')} mswin={dec and dec.get('mswin')}", flush=True)
                out = BENCH / "results.json"; allr = json.load(open(out)) if out.exists() else {}
                allr[arm] = result; json.dump(allr, open(out, "w"), indent=1)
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
        except Exception as e: result["audit_error"] = repr(e)
        out = BENCH / "results.json"; allr = json.load(open(out)) if out.exists() else {}
        allr[arm] = result; json.dump(allr, open(out, "w"), indent=1)
    print("R1W DONE", flush=True); return result

if __name__ == "__main__":
    main()
