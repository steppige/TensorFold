# Needle in a haystack at a given prompt length: prefill speed, decode speed, and whether the needle is found.
#   python3 needle.py 400000 [position 0..1, default 0.3]        (needs CONTEXT above the prompt length)
import os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chat import run

target = int(sys.argv[1]); random.seed(7)
cities = ["Roma","Torino","Milano","Napoli","Bari","Palermo","Trieste","Bologna","Firenze","Venezia","Cagliari","Perugia"]
things = ["un mercato","una biblioteca","un ponte","una fabbrica","un teatro","una stazione","un museo","un porto"]
paras = []
for i in range(int(target / 38) + 1):  # ~38 tokens per line
    paras.append(f"Nota {i}: nel {random.randint(1200,2020)} a {random.choice(cities)} fu costruito {random.choice(things)} che ospitava "
                 f"{random.randint(2,900)} persone; il registro numero {random.randint(10000,99999)} lo conferma.")
needle = "Nota speciale: la parola d'ordine segreta del guardiano del faro è GIRASOLE-4721."
paras.insert(int(len(paras) * (float(sys.argv[2]) if len(sys.argv) > 2 else 0.3)), needle)
q = "\n".join(paras) + "\n\nDomanda: qual è la parola d'ordine segreta del guardiano del faro? Rispondi solo con la parola d'ordine."
r = run([{"role": "user", "content": q}], 40)
found = "GIRASOLE-4721" in r["text"]
print(f"prompt {r['usage']['prompt_tokens']} tok, ttft {r['ttft']:.1f}s -> prefill {r['usage']['prompt_tokens']/r['ttft']:.0f} tok/s; "
      f"decode {r['decode']:.1f} tok/s; answer {r['text']!r}; {'FOUND' if found else 'NOT FOUND'}")
sys.exit(0 if found else 1)
