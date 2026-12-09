# Decode tok/s with 1..N concurrent chats, short prompts or ~25K-token prompts. Run on an otherwise idle server.
#   python3 mtpbench.py <tag> 1,4,8 [long]        LINES=820 gives ~25K tokens per long prompt
import json, os, random, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chat import run

OUT = os.environ.get("OUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
tag, ns = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
long = len(sys.argv) > 3 and sys.argv[3] == "long"
LINES = int(os.environ.get("LINES", "820"))
Q = ["Spiegami in modo semplice come funziona la fotosintesi.", "Scrivi una lettera formale al comune sui rifiuti ingombranti.",
     "Dieci consigli per risparmiare energia in casa d'inverno.", "Racconta una storia su un gatto che vive in un faro.",
     "Scrivi una funzione Python per il crivello di Eratostene e spiegala.", "Spiega la differenza tra TCP e UDP con esempi.",
     "Describe the history of the Republic of Venice in the Middle Ages.", "Write a short essay about the history of the printing press."]
def ctx(i):
    random.seed(100 + i)
    w = ["mercato", "biblioteca", "ponte", "teatro", "porto", "museo", "stazione", "fabbrica"]
    return "\n".join(f"Voce {k}: nel {random.randint(1200,2020)} a Venezia fu aperto un {random.choice(w)} con {random.randint(2,900)} posti." for k in range(LINES)) + "\n\n"
res = {}
for n in ns:
    out = [None]*n
    def one(i):
        p = (ctx(i) if long else "") + Q[i % len(Q)]
        out[i] = run([{"role": "user", "content": p}], 300)
    th = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    t0 = time.time(); [t.start() for t in th]; [t.join() for t in th]
    wall = time.time() - t0
    dec = [o["decode"] for o in out]
    # steady decode: only the span where every chat is past its prompt and none has ended (tokens from chars)
    lo = max(o["marks"][0][0] for o in out); hi = min(o["marks"][-1][0] for o in out); steady = 0.0
    if n > 1 and hi - lo > 2:
        for o in out:
            m = o["marks"]; k = o["usage"]["completion_tokens"] / max(1, m[-1][1])
            inside = [c for t, c in m if lo <= t <= hi]
            if inside: steady += (inside[-1] - inside[0]) * k / (hi - lo)
    else: steady = sum(dec)
    res[n] = dict(steady_total=steady, per_chat=sum(dec)/n, min=min(dec), total=sum(dec), wall=wall)
    print(f"{tag} {'long' if long else 'short'} n={n}: per chat {sum(dec)/n:.1f} tok/s (min {min(dec):.1f}), total {sum(dec):.1f} tok/s, "
          f"steady total {steady:.1f} tok/s ({steady/n:.1f} per chat), prompt {out[0]['usage']['prompt_tokens']} tok", flush=True)
os.makedirs(OUT, exist_ok=True)
json.dump(res, open(os.path.join(OUT, f"bench-{tag}-{'long' if long else 'short'}.json"), "w"))
