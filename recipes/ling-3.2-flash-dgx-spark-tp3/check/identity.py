# MTP correctness check: the same prompts at temperature 0, saved as JSON, plus decode speed.
# Run once with MTP=1 and once with MTP=0 (restart the server in between), then compare:
#   python3 identity.py mtp-on ; python3 identity.py mtp-off ; python3 identity.py --compare mtp-on mtp-off
# Prompts: 5 Italian chats, 1 tool-call round trip (2 calls, then the final answer), 1 ~35K-token prompt.
import json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chat import run

OUT = os.environ.get("OUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))

if sys.argv[1] == "--compare":
    a, b = (json.load(open(os.path.join(OUT, f"out-{t}.json"))) for t in sys.argv[2:4])
    same = 0
    for k in a:
        ka = {kk: a[k][kk] for kk in ("text", "calls", "final") if kk in a[k]}
        kb = {kk: b[k][kk] for kk in ("text", "calls", "final") if kk in b[k]}
        ok = ka == kb; same += ok
        print(f"{k}: {'identical' if ok else 'DIFFERENT'}")
    print(f"{same}/{len(a)} identical"); sys.exit(0 if same == len(a) else 1)

tag = sys.argv[1]
P = [
 ("it1", "Spiegami in modo semplice come funziona la fotosintesi, in circa 200 parole."),
 ("it2", "Scrivi una lettera formale a un comune per chiedere informazioni sulla raccolta differenziata dei rifiuti ingombranti."),
 ("it3", "Elenca dieci consigli pratici per risparmiare energia in casa durante l'inverno, con una breve spiegazione per ciascuno."),
 ("it4", "Racconta una breve storia (circa 250 parole) su un gatto che vive in un faro sulla costa."),
 ("it5", "Scrivi una funzione Python che calcola i numeri primi fino a N con il crivello di Eratostene e spiega il codice in italiano."),
]
TOOLS = [{"type":"function","function":{"name":"meteo","description":"Previsioni meteo per una città","parameters":{"type":"object","properties":{"citta":{"type":"string"},"giorni":{"type":"integer"}},"required":["citta"]}}},
         {"type":"function","function":{"name":"calcola","description":"Valuta un'espressione aritmetica","parameters":{"type":"object","properties":{"espressione":{"type":"string"}},"required":["espressione"]}}}]
def longdoc(n_notes):
    random.seed(11)
    cities=["Roma","Torino","Milano","Napoli","Bari","Palermo","Trieste","Bologna","Firenze","Venezia"]
    things=["un mercato","una biblioteca","un ponte","una fabbrica","un teatro","una stazione","un museo","un porto"]
    L=[f"Nota {i}: nel {random.randint(1200,2020)} a {random.choice(cities)} fu costruito {random.choice(things)} che ospitava {random.randint(2,900)} persone." for i in range(n_notes)]
    L.insert(n_notes//3, "Nota speciale: il codice della cassaforte del museo di Roma è 7-3-9-1.")
    return "\n".join(L)+"\n\nDomanda: qual è il codice della cassaforte del museo di Roma? Poi riassumi in cinque righe che tipo di informazioni contiene questo elenco."
out = {}
for name, p in P:
    r = run([{"role":"user","content":p}], 400)
    out[name] = dict(text=r["text"], usage=r["usage"], decode=r["decode"], ttft=r["ttft"])
    print(f"{tag} {name}: {r['usage']['completion_tokens']} tok decode {r['decode']:.1f} tok/s", flush=True)
msgs=[{"role":"system","content":"Sei un assistente. Rispondi sempre in italiano."},{"role":"user","content":"Che tempo farà a Roma nei prossimi 3 giorni? E quanto fa 17*23?"}]
r = run(msgs, 300, tools=TOOLS)
calls={}
for chunk in r["tools"]:
    for tc in chunk:
        i=tc.get("index",0); c=calls.setdefault(i,{"name":"","args":""})
        f=tc.get("function",{}); c["name"]+=f.get("name") or ""; c["args"]+=f.get("arguments") or ""
msgs.append({"role":"assistant","content":r["text"] or None,"tool_calls":[{"id":f"call_{i}","type":"function","function":{"name":c["name"],"arguments":c["args"]}} for i,c in calls.items()]})
for i,c in calls.items():
    msgs.append({"role":"tool","tool_call_id":f"call_{i}","content":{"meteo":'{"oggi":"pioggia, 14°C","domani":"nuvoloso, 15°C","dopodomani":"sole, 17°C"}',"calcola":'{"risultato":391}'}.get(c["name"],"{}")})
r2 = run(msgs, 300, tools=TOOLS)
out["tool"] = dict(text=r["text"], calls=calls, final=r2["text"], usage=[r["usage"], r2["usage"]], decode=r2["decode"])
print(f"{tag} tool: calls {list(c['name'] for c in calls.values())} final {r2['usage']['completion_tokens']} tok decode {r2['decode']:.1f}", flush=True)
r = run([{"role":"user","content":longdoc(1000)}], 300)
out["long"] = dict(text=r["text"], usage=r["usage"], decode=r["decode"], ttft=r["ttft"])
print(f"{tag} long: prompt {r['usage']['prompt_tokens']} tok, ttft {r['ttft']:.1f}s, {r['usage']['completion_tokens']} tok decode {r['decode']:.1f}", flush=True)
os.makedirs(OUT, exist_ok=True)
json.dump(out, open(os.path.join(OUT, f"out-{tag}.json"), "w"), ensure_ascii=False, indent=1)
