"""Text pre-flight for the 4,246 run. Pushes every training text through the exact training text path
([bn] prefix -> punc_norm -> EnTokenizer space handling -> tokenizer) and fails on problems.

  python preflight_text.py manifest  training_manifest.csv       <src_parent_dir>   # before make_ljspeech
  python preflight_text.py ljspeech  MyTTSDataset/metadata.csv   <src_parent_dir>   # the real training text

`manifest` mode mirrors make_ljspeech_bangla.py: csv.reader with default quoting (this reproduces the known
unclosed-quote bug that merges ~2,070 Google rows, exactly as in the released run) plus the 220-char filter.
`ljspeech` mode reads ID|RawText|NormText with QUOTE_NONE, like the toolkit's pd.read_csv(quoting=3); the
[bn] tag is already in NormText there.
Pass criteria: vocab 4,246; [bn] is one token; 0 rows over 254 tokens; rows with [UNK] <= 0.05%.
"""
import sys, csv, re, collections, statistics
mode, path = sys.argv[1], sys.argv[2]
sys.path.insert(0, sys.argv[3] if len(sys.argv) > 3 else ".")          # directory containing src/chatterbox_
from src.chatterbox_.tts import punc_norm
from tokenizers import Tokenizer
tk = Tokenizer.from_file(sys.argv[4] if len(sys.argv) > 4 else "tokenizer_4246.json"); V = tk.get_vocab()
MAX_TEXT_TOKENS, MAX_CHARS = 256 - 2, 220
def clean(t): return re.sub(r"\s+", " ", t.replace("|", " ")).strip()   # = make_ljspeech clean_text
texts = []
if mode == "manifest":
    rows = list(csv.reader(open(path, encoding="utf-8").read().splitlines(), delimiter="|"))[1:]
    texts = ["[bn]" + clean(r[1]) for r in rows if len(r) >= 2 and len(clean(r[1])) <= MAX_CHARS]
    print(f"manifest rows parsed {len(rows)} -> {len(texts)} after the {MAX_CHARS}-char filter")
else:
    for line in open(path, encoding="utf-8"):
        p = line.rstrip("\n").split("|")
        if len(p) >= 3: texts.append(p[2])
    print(f"LJSpeech rows {len(texts)}")
lens, unk_rows, long_rows, unk_chars, examples = [], 0, 0, collections.Counter(), []
for t in texts:
    s = punc_norm(t).replace(" ", "[SPACE]")
    e = tk.encode(s); lens.append(len(e.ids))
    if "[UNK]" in e.tokens:
        unk_rows += 1; examples.append(t[:80])
        for x, (a, b) in zip(e.tokens, e.offsets):
            if x == "[UNK]": unk_chars[s[a:b]] += 1
    if len(e.ids) > MAX_TEXT_TOKENS: long_rows += 1
bn_ok = all(tk.encode(punc_norm(t).replace(" ", "[SPACE]")).ids[0] == V["[bn]"] for t in texts[:200])
print(f"tokens/row mean {statistics.mean(lens):.1f} median {statistics.median(lens)} max {max(lens)}")
print(f"rows with UNK: {unk_rows} ({100*unk_rows/len(texts):.3f}%) chars {unk_chars.most_common(8)}")
for x in examples[:5]: print("   ", x)
print(f"rows over {MAX_TEXT_TOKENS} tokens: {long_rows} | [bn] first token (200 checked): {bn_ok} | vocab {len(V)}")
ok = len(V) == 4246 and bn_ok and long_rows == 0 and unk_rows <= 0.0005 * len(texts)
print("PREFLIGHT:", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
