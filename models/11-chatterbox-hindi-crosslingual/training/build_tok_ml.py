"""PROTOCOL_ML.md vocabularies and test manifests, built locally from FLEURS transcripts (eval/ml/<lang>/{train,dev,test}.tsv).
For each language:
  CHAR    = base 2,454-token Chatterbox tokenizer (the released 2,530 tokenizer minus its Bangla rows and [bn])
            + every character of the language's FLEURS text it lacks + the tag [xx]
  SUBK    = CHAR + the first K multi-character units learned by BPE (HF tokenizers, Whitespace pre-tokenizer) on the
            language's FLEURS train+dev transcripts; added as non-special added_tokens = greedy longest match, as for the
            Bangla 4,246 vocabulary. K in {300, 2000}.
  test    = unique FLEURS test sentences without digits or Latin letters (the ASR cannot score numerals; Latin = code-mixing),
            one human recording each (for the floor) -> v4/ml/<lang>/test.tsv (id, text, group) + test_human.tsv
Writes v4/ml/<lang>/tok_{char,sub300,sub2000}.json and prints vocabulary sizes and mean tokens per training sentence.
usage: python build_tok_ml.py"""
import json, re, os, copy, unicodedata as ud, statistics as st
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
K = os.environ.get("K4246", "/workspace/k4246")  # folder 09 of this repo on the pod
BASE = os.environ.get("BASE_TOKENIZER", "/workspace/chatterbox-finetuning/pretrained_models/tokenizer.json")  # the 2,530 BanglaBox tokenizer
LANGS = ["hi", "ar", "ru", "el", "ta", "am"]
NOLATIN = re.compile(r"[0-9A-Za-z]")
def rows(lang, split):
    out = []
    for l in open(f"{K}/eval/ml/{lang}/{split}.tsv", encoding="utf-8"):
        p = l.rstrip("\n").split("\t")
        if len(p) > 2: out.append((p[0], p[1], ud.normalize("NFC", p[2].replace("‌", "").replace('"', "").strip())))
    return out
base = json.load(open(BASE, encoding="utf-8"))
base["model"]["vocab"] = {t: i for t, i in base["model"]["vocab"].items() if i < 2454}
base["added_tokens"] = [a for a in base["added_tokens"] if a["id"] < 2454]
keep = set(base["model"]["vocab"])
def mok(m):
    a, b = m.split(" ") if isinstance(m, str) else m
    return a in keep and b in keep and (a + b) in keep
base["model"]["merges"] = [m for m in base["model"]["merges"] if mok(m)]
assert sorted(base["model"]["vocab"].values()) == list(range(2454))
def added(content, i): return {"id": i, "content": content, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": False}
def build(lang, units, out):
    d = copy.deepcopy(base); v = d["model"]["vocab"]; n = 2454
    for u in units:
        if u in v: continue
        v[u] = n; d["added_tokens"].append(added(u, n)); n += 1
    json.dump(d, open(out, "w", encoding="utf-8"), ensure_ascii=False); return n
for lang in LANGS:
    os.makedirs(f"{K}/v4/ml/{lang}", exist_ok=True)
    tr = rows(lang, "train") + rows(lang, "dev"); texts = sorted({t for _, _, t in tr})
    chars = sorted({c for t in texts + [t for _, _, t in rows(lang, "test")] for c in t if not c.isspace()} - set(base["model"]["vocab"]))
    tag = f"[{lang}]"
    bpe = Tokenizer(models.BPE(unk_token="[UNK]")); bpe.pre_tokenizer = pre_tokenizers.Whitespace()
    alpha = sorted({c for t in texts for c in t if not c.isspace()})
    bpe.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=len(alpha) + 2000 + 1, min_frequency=2, special_tokens=["[UNK]"],
                                                       initial_alphabet=alpha, show_progress=False))
    merges = json.loads(bpe.to_str())["model"]["merges"]
    learned = []
    for m in merges:
        u = "".join(m.split(" ") if isinstance(m, str) else m)
        if len(u) > 1 and u not in learned: learned.append(u)
    sizes = {}
    sizes["char"] = build(lang, chars + [tag], f"{K}/v4/ml/{lang}/tok_char.json")
    for k in (300, 2000):
        assert len(learned) >= k, (lang, len(learned))
        sizes[f"sub{k}"] = build(lang, chars + [tag] + learned[:k], f"{K}/v4/ml/{lang}/tok_sub{k}.json")
    # test manifest (+ one human recording per sentence for the floor)
    seen, test, human = set(), [], []
    for sid, f, t in rows(lang, "test"):
        if sid in seen or NOLATIN.search(t): continue
        seen.add(sid); test.append((f"{lang}_{sid}", t)); human.append((f"{lang}_{sid}", f, t))
    open(f"{K}/v4/ml/{lang}/test.tsv", "w", encoding="utf-8").writelines(f"{i}\t{t}\t{lang}_test\n" for i, t in test)
    open(f"{K}/v4/ml/{lang}/test_human.tsv", "w", encoding="utf-8").writelines(f"{i}\t{f}\t{t}\n" for i, f, t in human)
    lens = {}
    for name in ("char", "sub300", "sub2000"):
        tk = Tokenizer.from_file(f"{K}/v4/ml/{lang}/tok_{name}.json")
        enc = [tk.encode(tag + t.replace(" ", "[SPACE]")) for t in texts]
        lens[name] = (round(st.mean(len(e.ids) for e in enc), 1), sum(e.ids.count(1) for e in enc))
    print(f"{lang}: train+dev sents {len(texts)}, new chars {len(chars)}, BPE units learned {len(learned)}, sizes {sizes}, "
          f"tokens/sent (mean, UNK) {lens}, test sents {len(test)}")
