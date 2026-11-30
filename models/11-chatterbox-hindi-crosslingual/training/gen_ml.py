"""Generate the FLEURS test sentences for one multilingual system. Same model loading, decoding (GEN) and onset trim as
the released Bangla inference (infer.BanglaTTS), but the prompt is "[xx]" + text and no Bangla text normalisation is
applied. Retry rule as v3: retry only on a crash or empty output; unrecoverable -> silence (CER 1.0).
usage: python gen_ml.py <bundle_root> <out_dir> <manifest.tsv> <ref.wav> <lang>"""
import sys, os, csv, random, numpy as np, torch, soundfile as sf
root, out, man, ref, lang = sys.argv[1:6]
sys.path.insert(0, root); os.chdir(root)
from infer import BanglaTTS, GEN
assert torch.cuda.is_available(), "CUDA required"
tts = BanglaTTS(root, apply_grapheme_fix=False)
rows = [r for r in csv.reader(open(man, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) >= 3]
os.makedirs(f"{out}/d1", exist_ok=True); made = 0
for i, (cid, text, grp) in enumerate(rows):
    p = f"{out}/d1/{cid}.wav"
    if os.path.exists(p): continue
    w = None
    for attempt in range(4):
        s = 1000 + i + 100000 * attempt; random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
        try:
            with torch.no_grad(): wav = tts.m.generate(text=f"[{lang}]" + text, audio_prompt_path=ref, **GEN)
            w = tts._trim((wav[0] if isinstance(wav, tuple) else wav).squeeze().cpu().numpy())
            if len(w) >= int(0.2 * tts.sr): break
        except Exception as e: print(f"GEN_ERROR {cid} attempt {attempt}: {type(e).__name__}", flush=True); w = None
    if w is None or len(w) < int(0.2 * tts.sr): w = np.zeros(int(0.2 * tts.sr), dtype=np.float32)
    sf.write(p, w, tts.sr); made += 1
    if made % 100 == 0:
        import gc; del tts; gc.collect(); torch.cuda.empty_cache(); tts = BanglaTTS(root, apply_grapheme_fix=False)
print("GEN_DONE", flush=True)
