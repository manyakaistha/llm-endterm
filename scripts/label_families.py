"""Replace internal family names such as `kv-cache-size` in a finished lesson with readable labels. Usage: python3 scripts/lib_labels.py TOPIC..."""
import json, re, sys
UP = {"kv": "KV", "rope": "RoPE", "alibi": "ALiBi", "bpe": "BPE", "bert": "BERT", "gpt": "GPT", "bart": "BART", "nsp": "next sentence", "lm": "LM", "mqa": "MQA", "gqa": "GQA", "c4": "C4", "wordpiece": "WordPiece"}
F = {q["fam"] for q in json.load(open("data/bank.json"))["questions"]}
def nice(m):
    if m[1] not in F: return m[0]
    s = " ".join(UP.get(w, w) for w in m[1].split("-")); return s[0].upper() + s[1:]
for t in sys.argv[1:]:
    p = f"content/learn/{t}.md"; s = open(p).read(); n = re.sub(r"`([a-z0-9-]+)`", nice, s); open(p, "w").write(n); print(t, "changed" if n != s else "same")
    s = open(p).read(); n = re.sub(r"\| (\d+) to \1 \|", r"| \1 |", s); open(p, "w").write(n)  # "2 to 2" marks reads oddly
