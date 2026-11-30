"""PROTOCOL_ML.md CER: facebook/mms-1b-all with the language adapter. Normalisation on both sides: NFC, lower-case,
keep only letters, marks and digits (punctuation, whitespace, symbols, zero-width removed). CER = char Levenshtein / len(ref).
Also SECS (ECAPA, speechbrain) to the reference voice when --ref is given. Reads <id>.wav from each dir.
usage: python score_ml.py <lang> <manifest.tsv> <out.csv> <wav_dir> [--ref ref.wav]"""
import sys, os, glob, csv, unicodedata as ud, numpy as np, torch, soundfile as sf, torchaudio
lang, man, out, wd = sys.argv[1:5]; REF = sys.argv[sys.argv.index("--ref") + 1] if "--ref" in sys.argv else None
ISO = {"hi": "hin", "ar": "ara", "ru": "rus", "el": "ell", "ta": "tam", "am": "amh", "bn": "ben"}[lang]
assert torch.cuda.is_available(), "CUDA required"
def norm(t): return "".join(c for c in ud.normalize("NFC", t).lower() if ud.category(c)[0] in "LMN")
def cer(r, h):
    d = list(range(len(h) + 1))
    for i, x in enumerate(r, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(h, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[len(h)] / max(1, len(r))
def load16(p):
    x, sr = sf.read(p, dtype="float32", always_2d=True); w = torch.from_numpy(x.T.copy()).mean(0)
    return torchaudio.functional.resample(w, sr, 16000) if sr != 16000 else w
from transformers import Wav2Vec2ForCTC, AutoProcessor
proc = AutoProcessor.from_pretrained("facebook/mms-1b-all", target_lang=ISO)
model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all", target_lang=ISO, ignore_mismatched_sizes=True).cuda().eval()
rows = {l.split("\t")[0]: l.rstrip("\n").split("\t") for l in open(man, encoding="utf-8") if "\t" in l}
files = sorted(p for p in glob.glob(f"{wd}/*.wav") if os.path.basename(p)[:-4] in rows)
hyps = []
for k in range(0, len(files), 4):   # small batches: long FLEURS clips on a GPU shared with generators
    b = [load16(p).numpy() for p in files[k:k + 4]]
    x = proc(b, sampling_rate=16000, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad(): hyps += proc.batch_decode(model(**x).logits.argmax(-1))
secs = [""] * len(files)
if REF:
    from speechbrain.inference.speaker import EncoderClassifier
    enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": "cuda"})
    emb = lambda p: enc.encode_batch(load16(p).unsqueeze(0).cuda()).squeeze().cpu().numpy()
    r = emb(REF); secs = [f"{float(e @ r / (np.linalg.norm(e) * np.linalg.norm(r))):.4f}" for e in (emb(p) for p in files)]
with open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "group", "text", "asr_hypothesis", "cer", "secs"])
    for p, h, s in zip(files, hyps, secs):
        i = os.path.basename(p)[:-4]; w.writerow([i, rows[i][2], rows[i][1], h, f"{cer(norm(rows[i][1]), norm(h)):.4f}", s])
print(lang, out, len(files), "mean CER %.2f" % (100 * np.mean([cer(norm(rows[os.path.basename(p)[:-4]][1]), norm(h)) for p, h in zip(files, hyps)])), flush=True)
