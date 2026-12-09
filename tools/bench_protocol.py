#!/usr/bin/env python3
"""Strata decode/prefill benchmark per the agreed protocol.

Prefill ladder: 2048..250000 token targets, max_tokens=1, unique NONCE,
reasoning_effort=off, skip >= ctx-512, read prefill_tps (timings.prompt_per_second).
Decode: 5 deterministic scenarios, cold KV, temp as specified.
Agent: 8-task ReAct suite (one tool call per task).
"""
import json, os, random, string, sys, time, urllib.request, urllib.error

BASE = "http://127.0.0.1:8081"
KEY = "strata67"
OUT = "/home/nobara-user/bench67"
LADDER = [2048, 4096, 8192, 16384, 32768, 65536, 131072, 250000]
POST_TIMEOUT = 1500

os.makedirs(OUT, exist_ok=True)

def nonce():
    return "N" + "".join(random.choices(string.ascii_uppercase + string.digits, k=10))

def post(path, payload, timeout=POST_TIMEOUT):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

def health():
    req = urllib.request.Request(BASE + "/health", headers={"Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)

SENT = [
    "The harbour at dawn is quiet, gulls turning above slate water while the boats knock against the pier.",
    "A compiler lowers a syntax tree into instructions, folding constants and spilling registers when pressure rises.",
    "Rain moved across the valley in sheets, and the pines bent as if listening to something inside the wind.",
    "Retrieval systems rank documents by relevance, then rerank the top candidates with a slower cross encoder.",
    "The engineer measured throughput at each stage, noting where the queue depth exceeded the drain rate.",
    "Sourdough needs time: the starter bubbles, the dough rests, and the crumb opens only when the schedule is kind.",
    "Matrix multiplication dominates the profile, so the kernel tiles the operands and keeps the inner loop in registers.",
    "At the market the fishmonger stacked ice around silver bodies, calling prices over the noise of the crowd.",
    "A cache eviction policy decides which experts stay resident, trading hit rate against the cost of moving weights.",
    "The committee reviewed the proposal line by line, asking for evidence where the claims outran the data.",
    "Language models factor text into tokens, embed them, and attend across positions before predicting the next one.",
    "The old clock tower kept uneven time, and the town adjusted its appointments to its slow, stubborn rhythm.",
]

def corpus_text(nchars, seed):
    rnd = random.Random(seed)
    parts = []
    size = 0
    while size < nchars:
        s = rnd.choice(SENT) + " "
        parts.append(s)
        size += len(s)
    return "".join(parts)[:nchars]

def calib_ratio():
    """chars per token, measured on this model's tokenizer."""
    txt = nonce() + " " + corpus_text(6000, 1)
    d = post("/v1/chat/completions", {
        "model": MODEL, "max_tokens": 1, "temperature": 0,
        "reasoning_effort": "off",
        "messages": [{"role": "user", "content": txt}]})
    n = d["timings"]["prompt_n"]
    return len(txt) / max(n, 1)

def prefill_one(target, ratio):
    n = nonce()
    body = corpus_text(int(target * ratio), target)
    prompt = ("NONCE " + n + ". Ignore the following long reference text and reply with the single word ready.\n\n" + body)
    t0 = time.time()
    try:
        d = post("/v1/chat/completions", {
            "model": MODEL, "max_tokens": 1, "temperature": 0,
            "reasoning_effort": "off",
            "messages": [{"role": "user", "content": prompt}]})
    except Exception as e:
        return {"target": target, "error": repr(e)[:200], "wall_s": round(time.time() - t0, 1)}
    t = d.get("timings", {})
    return {"target": target, "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
            "prefill_tps": t.get("prompt_per_second"), "prefill_ms": t.get("prompt_ms"),
            "wall_s": round(time.time() - t0, 1)}

DECODE = [
    ("prose", 0.4, "Write a short story about a robot learning to paint.", 256),
    ("fib", 0.4, "Write a Python function to compute the nth Fibonacci number.", 256),
    ("json", 0.0, "Output ONLY a JSON object with keys name, age, city, hobbies describing a person.", 128),
    ("code", 0.0, "Write a Python function to merge two sorted lists into one sorted list.", 128),
    ("repeat", 0.0, "Repeat the following sentence verbatim over and over: the quick brown fox jumps over the lazy dog.", 256),
]

def decode_one(name, temp, prompt, mt):
    n = nonce()
    d = post("/v1/chat/completions", {
        "model": MODEL, "max_tokens": mt, "temperature": temp,
        "reasoning_effort": "off",
        "messages": [{"role": "user", "content": "NONCE %s. %s" % (n, prompt)}]})
    t = d.get("timings", {})
    return {"scenario": name, "temp": temp, "max_tokens": mt,
            "decode_tps": t.get("predicted_per_second"), "predicted_n": t.get("predicted_n"),
            "prompt_n": t.get("prompt_n"), "draft_n": t.get("draft_n"),
            "draft_accepted": t.get("draft_n_accepted"),
            "accept_pct": (100.0 * (t.get("draft_n_accepted") or 0) / t["draft_n"]) if t.get("draft_n") else None}

TOOLS = [
    {"type": "function", "function": {"name": "search_docs", "description": "Search the internal documentation.",
      "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "run_tests", "description": "Run the test suite for a directory.",
      "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a file from the repository.",
      "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
]
SYSTEM = "You are a coding agent. Use the provided tools when a task needs data you do not have. Do not answer from memory."

AGENT_TASKS = [
    ("Find where the expert cache is documented.", "search_docs"),
    ("Run the tests under tests/kernels and report the result.", "run_tests"),
    ("Open src/program/generate.cpp and summarise the argument parsing.", "read_file"),
    ("What is the weather in Taipei right now?", "get_weather"),
    ("Search the docs for the resident budget flag.", "search_docs"),
    ("Run the tests in tests/serve.", "run_tests"),
    ("Read README-MXFP4-RDNA.md and list its sections.", "read_file"),
    ("What is the weather in Hsinchu right now?", "get_weather"),
]

def agent_one(i, task, want):
    n = nonce()
    d = post("/v1/chat/completions", {
        "model": MODEL, "max_tokens": 128, "temperature": 0,
        "reasoning_effort": "off", "tools": TOOLS, "tool_choice": "auto",
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": "NONCE %s. %s" % (n, task)}]})
    t = d.get("timings", {})
    msg = d["choices"][0]["message"]
    calls = msg.get("tool_calls") or []
    got = calls[0]["function"]["name"] if calls else None
    return {"task": i + 1, "want_tool": want, "got_tool": got, "ok": got == want,
            "decode_tps": t.get("predicted_per_second"), "predicted_n": t.get("predicted_n")}

def main():
    global MODEL
    h = health()
    MODEL = h["model"]
    ctx = h.get("max_context") or 0
    res = {"model": MODEL, "context": ctx, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
           "prefill": [], "decode": [], "agent": []}
    print("model:", MODEL, "ctx:", ctx, flush=True)

    ratio = calib_ratio()
    res["chars_per_token"] = round(ratio, 3)
    print("chars/token: %.3f" % ratio, flush=True)

    for target in LADDER:
        if ctx and target >= ctx - 512:
            res["prefill"].append({"target": target, "skipped": ">= ctx-512"})
            print("prefill %d: skipped (>= ctx-512)" % target, flush=True)
            continue
        r = prefill_one(target, ratio)
        res["prefill"].append(r)
        print("prefill %-7d -> prompt_n=%-7s tps=%s wall=%ss" % (
            target, r.get("prompt_n"), (round(r["prefill_tps"], 1) if r.get("prefill_tps") else r.get("error")),
            r["wall_s"]), flush=True)
        json.dump(res, open(OUT + "/result.json", "w"), indent=1)

    for name, temp, prompt, mt in DECODE:
        r = decode_one(name, temp, prompt, mt)
        res["decode"].append(r)
        print("decode %-7s temp=%s tps=%s acc=%s" % (name, temp, round(r["decode_tps"] or 0, 1),
                                                     ("%.1f%%" % r["accept_pct"]) if r["accept_pct"] else "-"), flush=True)
        json.dump(res, open(OUT + "/result.json", "w"), indent=1)

    for i, (task, want) in enumerate(AGENT_TASKS):
        r = agent_one(i, task, want)
        res["agent"].append(r)
        print("agent %d/%d ok=%s tps=%.1f" % (i + 1, len(AGENT_TASKS), r["ok"], r["decode_tps"] or 0), flush=True)
        json.dump(res, open(OUT + "/result.json", "w"), indent=1)

    res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(res, open(OUT + "/result.json", "w"), indent=1)
    print("DONE ->", OUT + "/result.json", flush=True)

if __name__ == "__main__":
    main()
