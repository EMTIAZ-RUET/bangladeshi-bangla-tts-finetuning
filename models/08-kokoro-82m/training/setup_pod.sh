#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap a RunPod (or any CUDA) box for Kokoro-82M -> Bangla fine-tuning.
# Clones the kikiri-tts engine (patched StyleTTS2 + kokoro submodules), installs
# deps, wires in our Bangla scripts/config/symbols, fetches aux models + base
# weights. Run this from the kokoro_ft/ folder (scp the folder to the pod first).
#
#   export HF_TOKEN=hf_xxx          # needed for the private aux-models repo
#   bash setup_pod.sh
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

WORK="${WORK:-/workspace}"
KOKORO_FT="$(cd "$(dirname "$0")" && pwd)"          # this folder
KIKIRI="$WORK/kikiri-tts"
AUX_REPO="${AUX_REPO:-EMTIAZZ/bangladeshi-bangla-tts-styletts2}"   # holds styletts2_aux.tar.gz (Utils/ASR,JDC,PLBERT)
: "${HF_TOKEN:?set HF_TOKEN (for the private aux-models repo)}"

echo "[1/7] system deps"
apt-get update -qq && apt-get install -y -qq espeak-ng libsndfile1 git ffmpeg build-essential >/dev/null

echo "[2/7] clone kikiri-tts engine (+ submodules: patched StyleTTS2, kokoro)"
if [ ! -d "$KIKIRI" ]; then
  git clone --recurse-submodules https://github.com/semidark/kikiri-tts.git "$KIKIRI"
else
  git -C "$KIKIRI" submodule update --init --recursive
fi

echo "[3/7] python deps"
pip install -q accelerate transformers==4.46.3 librosa soundfile pyyaml tensorboard \
    munch phonemizer "huggingface_hub>=0.24" hf_transfer Cython tqdm pandas einops einops-exts \
    misaki >/dev/null
# torch/torchaudio assumed present in the pod image (Blackwell 5090 -> use a cu128 image).

echo "[4/7] wire in Bangla scripts + config + Kokoro symbol map"
cp "$KOKORO_FT"/scripts/*.py                 "$KIKIRI/scripts/"
cp "$KOKORO_FT"/configs/config_bangla_kokoro_ft.yml "$KIKIRI/configs/"
cp "$KOKORO_FT"/kokoro_symbols.py            "$KIKIRI/kokoro_symbols.py"             # our data-prep scripts import it (they add the kikiri root to sys.path)
cp "$KOKORO_FT"/kokoro_symbols.py            "$KIKIRI/training/kokoro_symbols.py"
cp "$KOKORO_FT"/kokoro_symbols.py            "$KIKIRI/StyleTTS2/kokoro_symbols.py"   # StyleTTS2 train_first/second import it
cp "$KOKORO_FT"/train.sh                     "$KIKIRI/train.sh"

echo "[5/7] build monotonic_align (StyleTTS2 alignment ext)"
cd "$KIKIRI/StyleTTS2"
if [ ! -d monotonic_align/build ] && ! python -c "import monotonic_align" 2>/dev/null; then
  git clone -q https://github.com/resemble-ai/monotonic_align.git 2>/dev/null || true
  ( cd monotonic_align && python setup.py build_ext --inplace >/dev/null 2>&1 ) || true
fi

echo "[5b/7] disable torch anomaly-detection in StyleTTS2/utils.py (fork leaves it ON -> 2-3x slower)"
python - <<'PY'
import re, os
p = "utils.py" if os.path.exists("utils.py") else "StyleTTS2/utils.py"
try:
    s=open(p).read()
    s2=re.sub(r'^(\s*)(torch\.autograd\.set_detect_anomaly\(True\))', r'\1# \2  # disabled: 2-3x slowdown',
              s, count=1, flags=re.M)
    open(p,"w").write(s2); print("  anomaly-detection disabled" if s2!=s else "  (pattern not found — ok)")
except Exception as e:
    print("  anomaly-detection patch skipped (non-fatal):", e)
PY

echo "[6/7] fetch aux models (ASR/JDC/PLBERT) into StyleTTS2/Utils"
python - <<PY
import os, tarfile
from huggingface_hub import hf_hub_download
p = hf_hub_download("$AUX_REPO", "styletts2_aux.tar.gz", repo_type="model", token=("$HF_TOKEN" or None))
with tarfile.open(p) as t: t.extractall("$KIKIRI/StyleTTS2")
print("aux extracted:", os.listdir("$KIKIRI/StyleTTS2/Utils"))
PY

echo "[7/7] convert Kokoro-82M base weights -> training/kokoro_base.pth"
cd "$KIKIRI"
python scripts/convert_weights.py --out-dir ./training
# PRE-FLIGHT (A): the converted base MUST carry Kokoro's own PL-BERT (bert) + the 5 inference
# components, else training feeds Kokoro-indexed tokens into a stock English PL-BERT -> garbage
# prosody with no error. Abort if any are missing.
python - <<'PY'
import torch, sys
net = torch.load("training/kokoro_base.pth", map_location="cpu")["net"]
need = ["bert","bert_encoder","text_encoder","decoder","predictor"]
missing = [k for k in need if k not in net]
print("  components in kokoro_base.pth:", sorted(net.keys()))
if missing: sys.exit(f"  FATAL: kokoro_base.pth missing {missing} — do NOT train (wrong PL-BERT/embeddings).")
print("  OK: bert + 5 inference components present.")
PY

cat <<DONE

✅ setup complete.  Engine: $KIKIRI

NEXT (see kokoro_ft/PROCESS.md for details):
  cd $KIKIRI
  # 0) audit phonemes (validate-everything):
  python scripts/audit_bangla_phonemes.py --metadata <metadata.csv> --sample 3000
  # 1) format dataset (our text-audio pairs -> Kokoro layout):
  python scripts/format_bangla_dataset.py --metadata <metadata.csv> --audio-root <root> --out-dir ./dataset
  # 2) build train/val lists + Bangla OOD:
  python scripts/make_bangla_lists.py --dataset ./dataset --out ./training
  # 3) verify, then TRAIN:
  bash train.sh
DONE
