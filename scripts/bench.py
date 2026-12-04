#!/usr/bin/env python3
"""bench.py [URL]: the benchmark behind the README table.

600-token decode on two prompts (a Rust function, a 300-word essay), greedy and the model card's sampling
(temperature 1.0, top_p 0.95, top_k 20), two passes each, then cold prefill at roughly 2k and 16k prompt tokens
(Python standard-library source files, summarised). tok/s is the server's own count after the first token.
Start the server with scripts/serve.sh (prompt cache off) so the prefill passes are cold.
BENCH_ONLY=prefill (or decode) in the environment runs that half alone."""
import json, os, sys, time, urllib.request, textwrap, argparse, inspect
ONLY = os.environ.get("BENCH_ONLY", "")
URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8055"
P = {"code": "Write a Rust function that parses a CSV line with quoted fields into a Vec<String>, with tests.",
     "essay": "Write a 300-word essay on why public libraries matter.",
     "summary2k": "Summarise what this Python module does in five bullet points.\n\n" + inspect.getsource(textwrap)[:9000],
     "long16k": "Summarise what this Python module does in five bullet points.\n\n" + inspect.getsource(argparse)[:70000]}
def chat(text, sampling, max_tokens, seed):
    b = {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "stream": True,
         "stream_options": {"include_usage": True}}
    b.update({"temperature": 0} if sampling == "greedy" else {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": seed})
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = None; tf = {}; usage = {}; spec = {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]": continue
            ev = json.loads(line[6:])
            ch = ev.get("choices") or []
            if ch and first is None and (ch[0].get("delta", {}).get("content") or ch[0].get("delta", {}).get("reasoning_content")):
                first = time.perf_counter()
            if "tensorfold" in ev and "tokens_per_second" in ev["tensorfold"]: tf = ev["tensorfold"]
            if ev.get("usage"): usage = ev["usage"]
            if ev.get("speculative"): spec = ev["speculative"]
    return first - t0 if first else None, tf, usage, spec
def show(kind, name, sampling, p, r):
    ttft, tf, u, sp = r
    pt, pre = u.get("prompt_tokens", 0), tf.get("prefill_seconds") or 0
    print(json.dumps({"kind": kind, "prompt": name, "sampling": sampling, "pass": p, "prompt_tokens": pt,
                      "completion_tokens": u.get("completion_tokens", 0), "prefill_tok_s": round(pt / pre, 1) if pre else None,
                      "ttft_s": round(ttft or 0, 3), "decode_tok_s": round(tf.get("tokens_per_second", 0), 2),
                      "tokens_per_round": round(sp.get("tokens_per_round", 0), 2), "accepted": sp.get("accepted"),
                      "drafted": sp.get("drafted")}), flush=True)
chat("Say hi.", "greedy", 8, 0)  # the kernels' first launches
for name in ("code", "essay") if ONLY != "prefill" else ():
    for sampling in ("greedy", "card"):
        for p in (1, 2): show("decode", name, sampling, p, chat(P[name], sampling, 600, 1234 + p))
for name in ("summary2k", "long16k") if ONLY != "decode" else ():
    for p in (1, 2): show("prefill", name, "greedy", p, chat(f"[run {time.time_ns()}]\n" + P[name], "greedy", 16, 0))
