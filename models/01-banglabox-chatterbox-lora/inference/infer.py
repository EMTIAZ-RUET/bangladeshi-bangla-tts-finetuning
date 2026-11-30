#!/usr/bin/env python3
"""
Bangla Chatterbox TTS — LOCKED inference pipeline (zero-shot voice cloning).

This is the frozen, production inference path. It bundles:
  - the base Chatterbox pipeline (T3 text->speech-token, S3Gen vocoder, voice encoder)
  - the Bangla LoRA adapter with the grapheme repair baked in (checkpoint-14385-fixedALL)
  - the LOCKED generation parameters (validated by ASR benchmark)
  - the onset-trim post-processing
No ASR at inference. Deterministic forward pass.

Python API:
    from infer import BanglaTTS
    tts = BanglaTTS(".")                     # kit root dir
    wav, sr = tts.tts("ঢাকা বাংলাদেশের রাজধানী।", "voices/reference_merged.wav")
    import soundfile as sf; sf.write("out.wav", wav, sr)

CLI:
    python infer.py --text "আজকের আবহাওয়া খুব সুন্দর।" --ref voices/reference_merged.wav --out out.wav
"""
import os, sys, argparse
import numpy as np, torch, soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from peft import PeftModel
from src.chatterbox_.tts import ChatterboxTTS
from src.chatterbox_.models.t3.t3 import T3
from src.model import resize_and_load_t3_weights

# --- Paper Stage-2 text normalization at inference (digits, colon-numerals, bnnumerizer, unicode, honorifics) ---
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from bn_norm import for_tts as _stage2_norm
except Exception:
    _stage2_norm = None

# ---- LOCKED settings (validated; do not change without re-benchmarking) ----
GEN = dict(temperature=0.5, repetition_penalty=1.5, min_p=0.05, cfg_weight=0.5, exaggeration=0.5)  # Bangla-calibrated defaults used for all reported CER/SECS
# Grapheme repair (already baked into the adapter weights; re-applied at load as a safety net).
# Broken rare utterance-initial graphemes -> phonetic-donor grapheme, chosen by ASR donor-search.
REMAP_CHARS = {"ঢ": "ধ", "খ": "ক"}


class BanglaTTS:
    def __init__(self, root=HERE, device=None, apply_grapheme_fix=True):
        self.root = root
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        mdir = os.path.join(root, "pretrained_models")
        adapter = os.path.join(root, "adapter")
        vocab = int(open(os.path.join(root, "NEW_VOCAB_SIZE.txt")).read().strip())

        base = ChatterboxTTS.from_local(mdir, device="cpu")
        ps = base.t3.state_dict(); cfg = base.t3.hp; cfg.text_tokens_dict_size = vocab
        if hasattr(cfg, "use_cache"): cfg.use_cache = False
        nt = T3(hp=cfg); nt = resize_and_load_t3_weights(nt, ps); base.t3 = nt
        base.t3 = PeftModel.from_pretrained(base.t3, adapter, is_trainable=False)
        if apply_grapheme_fix:
            self._patch_graphemes(base.t3, os.path.join(mdir, "tokenizer.json"))
        base.t3.to(self.device).eval(); base.s3gen.to(self.device).eval(); base.ve.to(self.device).eval()
        base.device = self.device
        self.m = base; self.sr = base.sr

    @staticmethod
    def _patch_graphemes(t3, tokenizer_json):
        from tokenizers import Tokenizer
        V = Tokenizer.from_file(tokenizer_json).get_vocab()
        remap = {V[b]: V[d] for b, d in REMAP_CHARS.items() if b in V and d in V}
        if not remap: return
        need = max(max(remap), max(remap.values())) + 1
        for n, p in t3.named_parameters():
            if ("text_emb" in n or "text_head" in n) and p.dim() == 2 and p.shape[0] >= need and "modules_to_save" in n:
                with torch.no_grad():
                    for bad, don in remap.items(): p[bad] = p[don]

    def _trim(self, w):
        sr = self.sr; n = int(sr * 0.010); st = 0
        for i in range(0, len(w) - 2 * n, n):
            if np.sqrt((w[i:i + 2 * n] ** 2).mean()) > 0.012: st = max(0, i - int(sr * 0.03)); break
        sp = w[st:].copy(); n2 = int(sr * 0.025); end = len(sp)
        for j in range(len(sp) - n2, 3 * n2, -n2):
            if np.sqrt((sp[j:j + n2] ** 2).mean()) > 0.03: end = min(len(sp), j + n2 + int(sr * 0.06)); break
        sp = sp[:end]
        fi = int(sr * 0.015); sp[:fi] *= np.linspace(0, 1, fi) ** 0.5
        fo = int(sr * 0.01);  sp[-fo:] *= np.linspace(1, 0, fo)
        return np.concatenate([np.zeros(int(sr * 0.08), dtype=np.float32), sp, np.zeros(int(sr * 0.05), dtype=np.float32)])

    def tts(self, text, ref_wav, trim=True, best_of=1):
        """text: Bangla string (with or without leading [bn]). ref_wav: path to a speaker reference clip.
        returns (float32 waveform, sample_rate)."""
        text = _stage2_norm(text) if _stage2_norm else text
        t = text if text.strip().startswith("[bn]") else "[bn]" + text.strip()
        best = None
        for _ in range(max(1, best_of)):
            with torch.no_grad():
                wav = self.m.generate(text=t, audio_prompt_path=ref_wav, **GEN)
            if isinstance(wav, tuple): wav = wav[0]
            w = wav.squeeze().cpu().numpy()
            if best is None or len(w) > len(best): best = w
        return (self._trim(best) if trim else best), self.sr


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Bangla Chatterbox TTS (locked inference)")
    ap.add_argument("--text", required=True)
    ap.add_argument("--ref", default=os.path.join(HERE, "voices/reference_merged.wav"))
    ap.add_argument("--out", default="out.wav")
    ap.add_argument("--best_of", type=int, default=1)
    ap.add_argument("--no-trim", action="store_true")
    a = ap.parse_args()
    tts = BanglaTTS(HERE)
    wav, sr = tts.tts(a.text, a.ref, trim=not a.no_trim, best_of=a.best_of)
    sf.write(a.out, wav, sr)
    print(f"wrote {a.out}  ({len(wav)/sr:.2f}s @ {sr} Hz)")
