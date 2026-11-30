#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Two-stage Kokoro-82M Bangla fine-tune. Run from the kikiri-tts clone root
# (setup_pod.sh copies this file there). Both stages read TOP-LEVEL config keys
# (batch_size, max_len, epochs_1st/2nd, pretrained_model, load_only_params).
# Convention (StyleTTS2): Stage 1 -> accelerate launch; Stage 2 -> plain python
# (Stage 2 uses MyDataParallel + SLM adversarial; accelerate/DDP breaks it).
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
CFG="${CFG:-../configs/config_bangla_kokoro_ft.yml}"   # path is relative to StyleTTS2/
cd "$(dirname "$0")/StyleTTS2"

# ── pre-flight (fail fast before GPU spend) ──────────────────────────────────
python - <<'PY'
import os, sys
from kokoro_symbols import symbols, dicts
assert len(symbols) == 178, f"symbols={len(symbols)} (must be 178)"
for f in ["../training/train_list.txt","../training/val_list.txt",
          "../training/OOD_texts.txt","../training/kokoro_base.pth"]:
    assert os.path.exists(f) and os.path.getsize(f) > 0, f"missing/empty: {f}"
# (B) every IPA char in the train list MUST be in the 178 vocab — TextCleaner SILENTLY drops
# unknown chars, corrupting phonemes for training AND inference. Abort if any are out-of-vocab.
V = set(dicts); bad = {}
for fn in ["../training/train_list.txt","../training/val_list.txt"]:
    for ln in open(fn, encoding="utf-8"):
        p = ln.split("|")
        if len(p) < 2: continue
        for c in p[1]:
            if c not in V: bad[c] = bad.get(c, 0) + 1
if bad:
    sys.exit(f"FATAL: {len(bad)} out-of-vocab IPA char(s) in the lists: "
             f"{sorted(bad)} — fix FIXUPS/format before training (would be silently dropped).")
print("pre-flight OK: symbols=178, lists+OOD+base present, 0 out-of-vocab IPA.")
PY

echo "── STAGE 1 (acoustic) — accelerate ──  Mel loss ~0.8 -> ~0.25"
accelerate launch train_first.py  --config_path "$CFG"

# hand-off safety: train_first writes first_stage.pth only at the very end; if Stage 1 crashed
# mid-run, copy the newest epoch_1st_*.pth to logs/kokoro-bangla/first_stage.pth before Stage 2.
echo "── STAGE 2 (prosody; SLM adversarial @ joint_epoch=6) — plain python ──"
echo "   KEY CHECK: Stage-2 Mel should START ~0.43 (Stage-1 loaded), NOT ~7.5 (random)."
echo "   If loss goes NaN at/after epoch 6, SLM is unstable -> set joint_epoch:10 to disable, resume."
python train_second.py --config_path "$CFG"

echo "✅ training done. Checkpoints in StyleTTS2/logs/kokoro-bangla/"
echo "   next: extract voicepack + test (see kokoro_ft/PROCESS.md step 6-7)"
