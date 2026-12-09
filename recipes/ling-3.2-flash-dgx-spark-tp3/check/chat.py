# Minimal streaming client for the OpenAI-compatible endpoint: text, reasoning, tool-call deltas, TTFT, decode tok/s.
#   python3 chat.py "prompt" [max_tokens]        LING_URL / LING_MODEL override the endpoint and the served name
import json, os, sys, time, urllib.request

URL = os.environ.get("LING_URL", "http://127.0.0.1:8000/v1/chat/completions")
MODEL = os.environ.get("LING_MODEL", "Ling-3.2-flash")

def run(msgs, max_tokens=600, think=False, url=URL, **kw):
    body = {"model": MODEL, "messages": msgs, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    if not think: body["reasoning_effort"] = "none"
    body.update(kw)
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    t0 = time.time(); first = None; text = ""; reason = ""; usage = None; tools = []; marks = []; chars = 0
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            d = json.loads(line[5:])
            if d.get("usage"): usage = d["usage"]
            for ch in d.get("choices", []):
                de = ch.get("delta", {})
                c = (de.get("content") or "") + (de.get("reasoning_content") or "")
                if c and first is None: first = time.time()
                if c: chars += len(c); marks.append((time.time(), chars))
                text += de.get("content") or ""; reason += de.get("reasoning_content") or ""
                if de.get("tool_calls"): tools.append(de["tool_calls"])
    t1 = time.time(); n = (usage or {}).get("completion_tokens", 0)
    dec = (n - 1) / (t1 - first) if first and n > 1 else 0
    return dict(text=text, reason=reason, usage=usage, ttft=(first or t1) - t0, decode=dec, tools=tools, marks=marks)

if __name__ == "__main__":
    r = run([{"role": "user", "content": sys.argv[1]}], int(sys.argv[2]) if len(sys.argv) > 2 else 600)
    print(r["text"]); print(f"--- ttft {r['ttft']:.2f}s decode {r['decode']:.1f} tok/s usage {r['usage']}")
