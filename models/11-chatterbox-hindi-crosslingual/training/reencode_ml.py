"""SUB training sets = the CHAR preprocessed set with ONLY text_tokens re-encoded (speech/prompt tokens and speaker
embeddings unchanged), using the preprocessor's recipe EnTokenizer.encode(punc_norm(NormText)) on metadata.csv.
--check: re-encode with the CHAR tokenizer and require identity with the stored CHAR ids (validates the recipe).
usage: python reencode_ml.py <tokenizer.json> <src preprocess dir> <dst dir> <metadata.csv> [--check]"""
import sys, os, torch
sys.path.insert(0, "/workspace/chatterbox-finetuning")
from src.chatterbox_.tts import punc_norm
from src.chatterbox_.models.tokenizers import EnTokenizer
tokp, S, D, meta = sys.argv[1:5]; CHECK = "--check" in sys.argv
tk = EnTokenizer(tokp)
M = {p[0]: p[2] for p in (l.rstrip("\n").split("|") for l in open(meta, encoding="utf-8")) if len(p) >= 3}
n = bad = 0
if not CHECK: os.makedirs(D, exist_ok=True)
for f in sorted(os.listdir(S)):
    if not f.endswith(".pt"): continue
    d = torch.load(f"{S}/{f}"); new = torch.tensor(tk.encode(punc_norm(M[f[:-3]])), dtype=d["text_tokens"].dtype)
    if CHECK: n += 1; bad += not torch.equal(new, d["text_tokens"]); continue
    if os.path.exists(f"{D}/{f}"): continue
    d["text_tokens"] = new; torch.save(d, f"{D}/{f}"); n += 1
if CHECK: print(f"CHECK {n - bad}/{n} identical"); sys.exit(0 if bad == 0 else 1)
print(f"re-encoded {n} -> {D}")
