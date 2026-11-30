#!/usr/bin/env bash
# Stage 1 on the pod: engine + deps + exact base models + 4,246 tokenizer + patches. Idempotent.
# Needs: /workspace/k4246 (this kit), /workspace/.hf_token (your Hugging Face token, read-only).
set -euo pipefail
W=/workspace; K=$W/k4246; TOOL=$W/chatterbox-finetuning
export HF_HUB_DISABLE_XET=1 PIP_ROOT_USER_ACTION=ignore
say(){ echo "[$(date +%H:%M:%S)] $*" | tee -a $W/STATUS; }

say "setup: apt"
(apt-get update -qq && apt-get install -y -qq ffmpeg git >/dev/null) || { dpkg --configure -a; apt-get install -f -y -qq; apt-get install -y -qq ffmpeg git >/dev/null; }

say "setup: clone engine pinned to the last commit before 2026-08-17 (the released run's era)"
[ -d "$TOOL/.git" ] || git clone -q https://github.com/gokhaneraslan/chatterbox-finetuning.git "$TOOL"
cd "$TOOL"
PIN=$(git rev-list -n 1 --before="2026-08-17" HEAD); git checkout -q "$PIN"; say "setup: engine commit $PIN"

say "setup: python deps (matched torch set 2.6.0 / 2.6.0 / 0.21.0 cu124; peft 0.17.1; transformers 4.46.3)"
timeout 1500 pip install -q --timeout 30 --retries 10 -r requirements.txt 2>&1 | tail -1 || true
timeout 1200 pip install -q --timeout 30 --retries 10 torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -1 || true
timeout 900 pip install -q --timeout 30 --retries 10 peft==0.17.1 transformers==4.46.3 tokenizers==0.20.3 safetensors soundfile librosa huggingface_hub hf_transfer tensorboard 2>&1 | tail -1 || true
python - <<'PY'
import torch; x = torch.randn(256, 256, device="cuda"); float((x @ x).sum())
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))
PY

say "setup: base models = exact files of the released model (EMTIAZZ/banglabox-bangladeshi-bangla-tts), sha256-verified"
mkdir -p pretrained_models
python - <<'PY'
from huggingface_hub import hf_hub_download
for f in ["t3_cfg.safetensors", "s3gen.safetensors", "ve.safetensors", "conds.pt"]:
    hf_hub_download("EMTIAZZ/banglabox-bangladeshi-bangla-tts", f"pretrained_models/{f}", local_dir="/workspace/_base")
PY
cp /workspace/_base/pretrained_models/* pretrained_models/
( cd pretrained_models && grep -v tokenizer.json "$K/base_models.sha256" | sha256sum -c - ) || { say "FATAL: base model checksum mismatch"; exit 1; }

say "setup: install the 4,246 tokenizer + our config + train.py"
cp "$K/tokenizer_4246.json" pretrained_models/tokenizer.json
[ "$(md5sum pretrained_models/tokenizer.json | cut -c1-8)" = "279be7d7" ] || { say "FATAL: tokenizer md5"; exit 1; }
cp "$K/config.py" src/config.py
cp "$K/train.py" train.py
cp "$K/make_ljspeech_bangla.py" "$K/preflight_text.py" .

say "setup: patch is_multilingual (== 2454 -> >= 2454) so the analyzer stays on with a 4,246 vocab"
python - <<'PY'
import glob
for p in glob.glob("src/chatterbox_/models/t3/modules/t3_config.py"):
    s = open(p).read()
    if "self.text_tokens_dict_size == 2454" in s:
        open(p, "w").write(s.replace("self.text_tokens_dict_size == 2454", "self.text_tokens_dict_size >= 2454")); print("patched", p)
    else:
        print("pattern not present (already patched or upstream changed):", p)
PY
python -c "import json;from src.config import TrainConfig as C;v=len(json.load(open('pretrained_models/tokenizer.json'))['model']['vocab']);assert v==C().new_vocab_size==4246,v;print('vocab OK',v)"
touch $W/SETUP_OK; say "setup: DONE"
