"""PROTOCOL_ML.md data prep for one language, on a pod. Downloads FLEURS (<config>) train/dev/test audio and writes
  /workspace/ml/<lang>/data/MyTTSDataset/{wavs/<id>.wav, metadata.csv}   (train+dev; ID|Raw|[xx]Raw, LJSpeech format)
  /workspace/ml/<lang>/human/d1/<test id>.wav                              (one recording per test sentence: the floor)
  /workspace/ml/<lang>/ref.wav                                            (reference voice: first dev clip of 4-10 s)
Text is FLEURS raw transcription, NFC, quote marks and ZWNJ removed (same cleaning as build_tok_ml.py).
usage: python prep_ml.py <lang>"""
import sys, os, csv, tarfile, unicodedata as ud, soundfile as sf
from huggingface_hub import hf_hub_download
lang = sys.argv[1]; CFG = {"hi": "hi_in", "ar": "ar_eg", "ru": "ru_ru", "el": "el_gr", "ta": "ta_in", "am": "am_et"}[lang]
W = "/workspace"; K = f"{W}/k4246"; R = f"{W}/ml/{lang}"; D = f"{R}/data/MyTTSDataset"
os.makedirs(f"{D}/wavs", exist_ok=True); os.makedirs(f"{R}/human/d1", exist_ok=True)
tok = open(f"{W}/.hf_token").read().strip()
clean = lambda t: ud.normalize("NFC", t.replace("‌", "").replace('"', "").strip())
def rows(split):
    return [l.rstrip("\n").split("\t") for l in open(f"{K}/eval/ml/{lang}/{split}.tsv", encoding="utf-8") if len(l.split("\t")) > 2]
human = {f: i for i, f, _ in (l.rstrip("\n").split("\t") for l in open(f"{K}/v4/ml/{lang}/test_human.tsv", encoding="utf-8"))}
want = {}
for split in ("train", "dev"):
    for p in rows(split): want[p[1]] = (split, f"{lang}_{p[1][:-4]}", clean(p[2]))   # non-numeric ids: the engine reads metadata with pandas, no dtype=str
meta, ref = [], None
for split in ("train", "dev", "test"):
    tgz = hf_hub_download("google/fleurs", f"data/{CFG}/audio/{split}.tar.gz", repo_type="dataset", token=tok)
    with tarfile.open(tgz) as t:
        for m in t:
            b = os.path.basename(m.name)
            if not m.isfile(): continue
            if split == "test":
                if b in human: open(f"{R}/human/d1/{human[b]}.wav", "wb").write(t.extractfile(m).read())
                continue
            if b not in want: continue
            data = t.extractfile(m).read(); out = f"{D}/wavs/{want[b][1]}.wav"; open(out, "wb").write(data)
            meta.append((want[b][1], want[b][2]))
            if split == "dev" and ref is None:
                dur = sf.info(out).duration
                if 4 <= dur <= 10: ref = out
    print(split, "done", flush=True)
with open(f"{D}/metadata.csv", "w", encoding="utf-8") as f:
    for i, t in meta: f.write(f"{i}|{t.replace('|', ' ')}|[{lang}]{t.replace('|', ' ')}\n")
import shutil; shutil.copy(ref, f"{R}/ref.wav")
print(f"{lang}: {len(meta)} training clips, {len(os.listdir(f'{R}/human/d1'))} human test clips, ref {os.path.basename(ref)}", flush=True)
open(f"{R}/PREP_DONE", "w").write("ok")
