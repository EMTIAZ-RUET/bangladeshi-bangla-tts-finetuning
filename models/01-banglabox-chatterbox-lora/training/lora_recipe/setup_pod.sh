#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap a CUDA pod for Chatterbox → Bangla fine-tuning.
# Uses gokhaneraslan/chatterbox-finetuning as the engine; layers our Bangla
# tokenizer-extension + Brahmic warm-start + [bn] tag + config + hardening on top.
# Run from chatterbox_ft/.
#
#   export BANGLA_METADATA=/workspace/tier_a_scripts_final.csv   # your CSV
#   export BANGLA_AUDIO_ROOT=/workspace/wavs                     # dir with the matching audio
#   export BANGLA_AUDIO_BY_ID=1                                  # tier_a-style: audio at <root>/<id>.wav
#   export BANGLA_ID_COL=id  BANGLA_TEXT_COL=normalized_text     # (id-based mode only)
#   bash setup_pod.sh
#
# IMPORTANT: do NOT re-run `python setup.py` after this completes — it re-downloads the
# BASE tokenizer and would clobber the Bangla-extended tokenizer.json (breaking inference).
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
WORK="${WORK:-/workspace}"
FT="$(cd "$(dirname "$0")" && pwd)"
TOOL="$WORK/chatterbox-finetuning"
: "${BANGLA_METADATA:?set BANGLA_METADATA=path to your CSV}"
: "${BANGLA_AUDIO_ROOT:?set BANGLA_AUDIO_ROOT=dir holding the matching audio}"

echo "[1/11] system deps"
apt-get update -qq && apt-get install -y -qq ffmpeg git >/dev/null

echo "[2/11] clone engine (gokhaneraslan/chatterbox-finetuning)"
[ -d "$TOOL" ] || git clone -q https://github.com/gokhaneraslan/chatterbox-finetuning.git "$TOOL"
cd "$TOOL"
# (recommended: pin to a known-good commit here — `git checkout <sha>` — so upstream edits
#  can't silently drift the train.py anchor the warm-start patch relies on.)

echo "[3/11] python deps"
pip install -q -r requirements.txt 2>&1 | tail -1
pip install -q "peft>=0.11" tokenizers 2>&1 | tail -1

echo "[3b/11] GPU/torch sanity — guard the torch==2.6 pin that BRICKS Blackwell (RTX 50xx, sm_120)"
python - <<'PY' || GPU_BROKEN=1
import torch
ok = torch.cuda.is_available()
name = torch.cuda.get_device_name(0) if ok else "(no cuda)"
try:
    x = torch.randn(256,256,device="cuda"); float((x@x).sum()); matmul=True
except Exception as e:
    matmul=False; print("matmul FAILED:", e)
print(f"torch {torch.__version__} cuda {torch.version.cuda} avail={ok} dev={name} matmul={matmul}")
import sys; sys.exit(0 if (ok and matmul) else 1)
PY
if [ "${GPU_BROKEN:-0}" = "1" ]; then
  echo "  >>> torch cannot run on this GPU (likely the torch==2.6 pin on a Blackwell card)."
  echo "  >>> Installing a CUDA 12.8 build. If this is NOT Blackwell, ignore/skip."
  pip install -q --force-reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -1
  python -c "import torch;x=torch.randn(8,8,device='cuda');print('torch ok after cu128 reinstall', float((x@x).sum()))"
fi

echo "[4/11] install our Bangla config + scripts into the engine"
cp "$FT/config_bangla.py"                    src/config.py
cp "$FT/scripts/extend_tokenizer_bangla.py"  ./extend_tokenizer_bangla.py
cp "$FT/scripts/bangla_warmstart.py"         ./bangla_warmstart.py
cp "$FT/scripts/make_ljspeech_bangla.py"     ./make_ljspeech_bangla.py
cp "$FT/scripts/validate_dataset.py"         ./validate_dataset.py

echo "[5/11] download Chatterbox base models + grapheme tokenizer (is_turbo=False)"
python setup.py     # -> pretrained_models/{ve,t3_cfg,s3gen}.safetensors, conds.pt, tokenizer.json

echo "[6/11] build LJSpeech dataset (train on normalized_text; guards: min-dur>=6 [loss masks first ~3s], text-len, [bn] tag)"
IDFLAGS=""
if [ "${BANGLA_AUDIO_BY_ID:-0}" = "1" ]; then
  IDFLAGS="--audio-by-id --id-col ${BANGLA_ID_COL:-id} --text-col ${BANGLA_TEXT_COL:-normalized_text}"
fi
python make_ljspeech_bangla.py \
    --metadata "$BANGLA_METADATA" --audio-root "$BANGLA_AUDIO_ROOT" $IDFLAGS \
    --out-dir ./MyTTSDataset --min-dur 6 --max-dur 12 --max-text-chars 220 \
    --lang-tag "[bn]" --workers "$(nproc)"

echo "[7/11] extend tokenizer with Bangla (raw+NFKD union) + Brahmic warm-start map + [bn] tag"
python extend_tokenizer_bangla.py \
    --tokenizer pretrained_models/tokenizer.json \
    --metadata  MyTTSDataset/metadata.csv \
    --out       pretrained_models/tokenizer.json \
    --map-out   brahmic_init_map.json --lang-tag "[bn]"
NEWVOCAB="$(cat NEW_VOCAB_SIZE.txt)"
echo "      NEW_VOCAB_SIZE=$NEWVOCAB"

echo "[7b/11] PRE-FLIGHT: validate the dataset (fail fast before any GPU spend)"
python validate_dataset.py --dataset ./MyTTSDataset --lang-tag "[bn]"

echo "[8/11] inject new_vocab_size into src/config.py"
python - "$NEWVOCAB" <<'PY'
import re, sys
n=sys.argv[1]; s=open("src/config.py").read()
s=re.sub(r"new_vocab_size:\s*int\s*=\s*\d+", f"new_vocab_size: int = {n}", s, count=1)
open("src/config.py","w").write(s); print(f"   set new_vocab_size = {n}")
PY

echo "[9/11] patch train.py: Brahmic warm-start (HARD-FAIL if anchor missing) + resume-from-checkpoint"
python - <<'PY'
import sys
p="train.py"; s=open(p).read()
anchor="new_t3_model = resize_and_load_t3_weights(new_t3_model, pretrained_t3_state_dict)"
inject=("\n    from bangla_warmstart import apply_brahmic_warmstart\n"
        "    apply_brahmic_warmstart(new_t3_model, \"brahmic_init_map.json\")")
if "apply_brahmic_warmstart" not in s:
    if anchor not in s:
        sys.exit("FATAL: warm-start anchor not found in train.py — upstream drifted. "
                 "Without warm-start you train mean-init only -> autoencoder collapse. Fix the anchor.")
    s=s.replace(anchor, anchor+inject, 1); print("   warm-start patched")
# resume-from-checkpoint so a crash/OOM doesn't restart from epoch 0
if "get_last_checkpoint" not in s:
    s=s.replace("from transformers import Trainer, TrainingArguments",
                "from transformers import Trainer, TrainingArguments\nfrom transformers.trainer_utils import get_last_checkpoint")
    s=s.replace("trainer.train()",
                "trainer.train(resume_from_checkpoint=(get_last_checkpoint(cfg.output_dir) "
                "if os.path.isdir(cfg.output_dir) else None))")
    print("   resume-from-checkpoint patched")
open(p,"w").write(s)
PY

echo "[10/11] patch is_multilingual so extending vocab past 2454 keeps AlignmentStreamAnalyzer ON"
python - <<'PY'
# is_multilingual is hardcoded '== 2454'; our extended vocab (2530) would flip it False and
# DISABLE the anti-hallucination / EOS / repetition analyzer at inference (incl. the callback
# samples we judge by ear). Relax to '>= 2454'.
import glob
hits=glob.glob("src/chatterbox_/models/t3/modules/t3_config.py")
patched=False
for p in hits:
    s=open(p).read()
    if "self.text_tokens_dict_size == 2454" in s:
        open(p,"w").write(s.replace("self.text_tokens_dict_size == 2454",
                                    "self.text_tokens_dict_size >= 2454"))
        patched=True; print(f"   patched is_multilingual in {p}")
if not patched:
    print("   WARN: is_multilingual pattern not found — verify AlignmentStreamAnalyzer stays enabled at inference")
PY

echo "[11/11] PRE-FLIGHT: assert tokenizer vocab count == config.new_vocab_size (the #1 run-killer)"
python - <<'PY'
import json
from src.config import TrainConfig
v=len(json.load(open("pretrained_models/tokenizer.json"))["model"]["vocab"])
n=TrainConfig().new_vocab_size
assert v==n, f"FATAL VOCAB MISMATCH: tokenizer has {v} tokens but config.new_vocab_size={n}"
print(f"   OK: tokenizer vocab {v} == new_vocab_size {n}")
PY

cat <<DONE

✅ setup complete + pre-flight passed. Engine: $TOOL

BEFORE TRAINING:
  1) Put an UNSEEN Bangla reference clip at:  $TOOL/speaker_reference/heldout_bangla.wav
     (held-out speaker — never a training clip; denoise it: highpass=70,afftdn,lowpass=11000)
  2) Confirm src/config.py: is_turbo=False, is_lora=True, new_vocab_size=$NEWVOCAB
  3) 5-STEP DRY RUN first: if step-1 loss is ≥1e3 (vocab/index bug) or never leaves ~3.2
     (posterior collapse), ABORT — do not burn hours. Healthy = clear drop then gradual decline.

TRAIN:  cd $TOOL && python train.py
  * Judge by EAR from the callback WAVs (chatterbox_output/), NOT the loss.
  * EARLY-STOP probe: synthesize a held-out reference + text NOT in training; if output copies
    the reference / ignores the text -> posterior collapse, stop and add data/dropout.
  * Keep the EARLIEST checkpoint that sounds right (over-training collapses to silence/babble).

INFER (Bangla):  prepend "[bn]" to text; language_id=None; cfg_weight=0.0; max_new_tokens=4096;
  temp 0.6 / top_p 0.92 / repetition_penalty 1.25; reuse prepare_conditionals() across a loop;
  RE-INSTANTIATE the model per clip in batch eval (AlignmentStreamAnalyzer hook-leak, PR #510).
DONE
