#!/usr/bin/env python3
"""Task C first approved batch: P0 (baseline spec5/conf0.5), R1 (--spec 8), R2 (--lookup-max-t 8).

Replication of the orchestrator's tune8 probe (live tune-logs/tune8_spec.py): same three
prompts, nonce-prefixed, 512 tok, sampled (temp/top_p/top_k from the base config), timings
predicted_per_second + draft fields; plus per-request log parsing (decode timing line and
the serve 'drafts accepted' line). Config-only changes; engine binary is the live one
(executed read-only), everything writable lives under bench-c/.
"""
import json, os, re, resource, shutil, signal, subprocess, time, urllib.request, uuid
from pathlib import Path

WT = Path("/var/home/aaltamirano/Documents/GitHub/wt-opt-c")
LIVE = Path("/var/home/aaltamirano/Documents/GitHub/strata-mxfp4-rdna")
BENCH = WT / "bench-c"
RUN = BENCH / "run"
LOGS = BENCH / "logs"
CFGS = BENCH / "configs"
PORT = 18082
BASE_URL = f"http://127.0.0.1:{PORT}"
MODEL = "qwen3.8-flash-next-coder-pruned-mxfp4-dflash2-pinned"
PY = str(LIVE / ".venv/bin/python")

for d in (RUN, LOGS, CFGS):
    d.mkdir(parents=True, exist_ok=True)
try:
    resource.setrlimit(resource.RLIMIT_MEMLOCK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
except Exception as e:
    print(f"ulimit -l: {e}", flush=True)

BASE = json.load(open(LIVE / "configs/coder-pruned-mxfp4-mtp-pinned.json"))
PRISTINE = BENCH / "profile-pristine.bin"
if not PRISTINE.exists():
    shutil.copyfile(LIVE / "data/expert-profile-coder.bin", PRISTINE)
PROFILE = RUN / "profile.bin"

PROMPTS = {
    "code": "Write a Python LRU cache implementation with get and put, with full docstrings and comments.:",
    "markdown": "Write a markdown report on cache replacement policies with headings, a table comparing LRU, LFU and ARC, and bullet-point conclusions.:",
    "prose": "Write a short prose essay of several paragraphs about how CPU caches evolved over the last three decades.:",
}
REPEATS = 3

def setflag(a, flag, *vals):
    while flag in a:
        i = a.index(flag); del a[i:i+1+len(vals)]
    a.extend([flag, *vals])

def make_config(arm):
    cfg = json.loads(json.dumps(BASE))
    a = cfg["args"]
    if arm == "r1_spec8":
        setflag(a, "--spec", "8")
    elif arm == "r2_lookup8":
        setflag(a, "--lookup-max-t", "8")
    elif arm != "p0":
        raise ValueError(arm)
    setflag(a, "--expert-profile", str(PROFILE))
    setflag(a, "--expert-profile-save", str(PROFILE))
    cfg["cwd"] = str(RUN)
    cfg["log"] = str(LOGS / f"{arm}.log")
    cfg["port"] = PORT
    p = CFGS / f"{arm}.json"
    json.dump(cfg, open(p, "w"), indent=1)
    return p

DEC_RE = re.compile(r"(\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = adapt wait ([\d.]+) \+ verify [\d.]+ \(GPU-reach wait ([\d.]+) \+ per-layer host ([\d.]+).*?CPU experts ([\d.]+) \(([\d.]+) entries\), VRAM hits ([\d.]+), PCIe ([\d.]+)")
ACC_RE = re.compile(r"drafts accepted (\d+) of (\d+)")
SFX_RE = re.compile(r"suffix drafts: (\d+) windows, (\d+) of (\d+) drafts accepted")

def probe(text, max_tokens=512):
    body = {"model": MODEL,
            "messages": [{"role": "user", "content": "Nonce " + str(uuid.uuid4()) + ". " + text}],
            "max_tokens": max_tokens}
    for k in ("temperature", "top_p", "top_k"):
        if k in BASE.get("sampling", {}):
            body[k] = BASE["sampling"][k]
    req = urllib.request.Request(BASE_URL + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    t = d.get("timings", {})
    return {"wall_s": round(time.time()-t0, 2),
            "tps": t.get("predicted_per_second"), "predicted_n": t.get("predicted_n"),
            "prompt_n": t.get("prompt_n"), "prompt_s": t.get("prompt_per_second"),
            "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted")}

def wait_ready(proc, timeout=900):
    t0 = time.time()
    while time.time()-t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(BASE_URL + "/v1/models", timeout=5) as r:
                if b"coder-pruned" in r.read():
                    return True
        except Exception:
            pass
        time.sleep(5)
    return False

def read_new(logpath, off):
    try:
        with open(logpath, "rb") as f:
            f.seek(off); data = f.read(); return data.decode(errors="ignore"), f.tell()
    except Exception:
        return "", off

def run_arm(arm):
    cfgp = make_config(arm)
    shutil.copyfile(PRISTINE, PROFILE)
    logpath = LOGS / f"{arm}.log"
    if logpath.exists():
        logpath.unlink()
    env = dict(os.environ, STRATA_MXFP4_FP8="1", STRATA_MXFP4_FOLDED="0")
    proc = subprocess.Popen([PY, "-m", "serve.server", "--engine", "strata",
                             "--config", str(cfgp), "--port", str(PORT), "--host", "127.0.0.1"],
                            cwd=str(WT), env=env, start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    result = {"arm": arm, "ok": False, "runs": []}
    try:
        if not wait_ready(proc):
            result["error"] = f"failed to start exit={proc.poll()}"
            print(f"{arm}: FAILED TO START exit={proc.poll()}", flush=True)
            return result
        time.sleep(3)
        text, off = read_new(logpath, 0)
        result["startup_excerpt"] = [l[:250] for l in text.splitlines()
                                     if any(k in l for k in ("slot sessions", "slot drafters", "free", "expert cache", "window", "WARNING", "lookup", "capped", "is off", "READY"))][:40]
        # warm-up (discarded): code prompt, captures graphs incl. any new T size
        try:
            w = probe(PROMPTS["code"])
            print(f"{arm} warmup: {w}", flush=True)
        except Exception as e:
            print(f"{arm} warmup error: {e}", flush=True)
        for pname, ptext in PROMPTS.items():
            for rep in range(1, REPEATS+1):
                try:
                    r = probe(ptext)
                except Exception as e:
                    r = {"error": repr(e)[:300]}
                    print(f"{arm} {pname}#{rep}: ERROR {e}", flush=True)
                # collect log lines emitted by this request
                dec, acc, sfx = None, None, None
                for _ in range(20):
                    new, off2 = read_new(logpath, off)
                    m = DEC_RE.search(new)
                    a = ACC_RE.search(new)
                    if m and a:
                        off = off2
                        g = m.groups()
                        dec = {"windows": int(g[0]), "avgT": float(g[1]), "tokwin": float(g[2]),
                               "mswin": float(g[3]), "adaptwait": float(g[4]), "gpuwait": float(g[5]),
                               "host": float(g[6]), "cpuexp": float(g[7]), "entries": float(g[8]),
                               "hits": float(g[9]), "pcie": float(g[10])}
                        acc = {"accepted": int(a.group(1)), "of": int(a.group(2)),
                               "pct": round(100.0*int(a.group(1))/max(1, int(a.group(2))), 1)}
                        s = SFX_RE.search(new)
                        if s: sfx = list(s.groups())
                        break
                    time.sleep(0.5)
                r.update({"prompt": pname, "rep": rep, "decode": dec, "acc_log": acc, "suffix": sfx})
                if not dec or not acc:
                    new, off = read_new(logpath, off)
                    r["log_missing"] = ("decode" if not dec else "") + (" acc" if not acc else "")
                result["runs"].append(r)
                print(f"{arm} {pname}#{rep}: tps={r.get('tps')} acc={acc} tokwin={dec and dec.get('tokwin')} "
                      f"mswin={dec and dec.get('mswin')} gpuwait={dec and dec.get('gpuwait')} host={dec and dec.get('host')}", flush=True)
        result["ok"] = True
    finally:
        try: os.killpg(proc.pid, signal.SIGTERM)
        except Exception: pass
        time.sleep(5)
        try: os.killpg(proc.pid, signal.SIGKILL)
        except Exception: pass
        time.sleep(2)
        try:
            txt = logpath.read_text(errors="ignore") if logpath.exists() else ""
            result["audit"] = {k: txt.count(k) for k in
                               ("draft rows out of range", "no VRAM for the", "WARNING", "is off",
                                "--lookup-max-t", "windows capped")}
            result["audit_lines"] = [l[:250] for l in txt.splitlines()
                                     if any(k in l for k in ("draft rows out of range", "no VRAM for the", "WARNING", "is off", "windows capped"))][:20]
        except Exception as e:
            result["audit_error"] = repr(e)
    return result

def main():
    arms = ["p0", "r1_spec8", "r2_lookup8"]
    out = BENCH / "results.json"
    results = {}
    if out.exists():
        try: results = json.load(open(out))
        except Exception: results = {}
    for arm in arms:
        res = run_arm(arm)
        results[arm] = res
        json.dump(results, open(out, "w"), indent=1)
        print(f"=== {arm} done ok={res.get('ok')} saved ===", flush=True)
    print("BATCH_C DONE", flush=True)

if __name__ == "__main__":
    main()
