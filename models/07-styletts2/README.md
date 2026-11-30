<img src="header.png" alt="07 · StyleTTS 2 (Path A)" width="100%">

# 07 · StyleTTS 2 (Path A: fine-tune StyleTTS 2 directly)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-styletts2-yellow?logo=huggingface)](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-styletts2)

StyleTTS 2 (the architecture behind Kokoro-82M) fine-tuned for Bangla from the public LibriTTS checkpoint, with
espeak-ng `bn` phonemes mapped to StyleTTS 2's 178-symbol table. For fine-tuning Kokoro-82M itself, see
[08-kokoro-82m](../08-kokoro-82m/).

## ⚡ Quick start

```bash
huggingface-cli download EMTIAZZ/bangladeshi-bangla-tts-styletts2 --local-dir styletts2-bangla && cd styletts2-bangla
sudo apt-get install -y espeak-ng          # macOS: brew install espeak-ng
tar -xzf styletts2_repo.tgz && tar -xzf styletts2_aux.tar.gz
pip install -r StyleTTS2/requirements.txt phonemizer munch soundfile librosa
python bangla_infer.py bangla_final_infer.pth     # edit REF and OUT_DIR at the top first
```

## 🏋️ Train it yourself

[`training/TRAINING.md`](training/TRAINING.md) is the step-by-step guide:

```bash
python training/scripts/prepare_dataset.py --metadata metadata.csv --audio-root audio --out-dir Data --trim-silence
python training/scripts/audit_phonemes.py Data/train_list.txt Data/val_list.txt     # set n_token
accelerate launch --mixed_precision=fp16 --num_processes=1 train_finetune_accelerate.py \
    --config_path Configs/config_bangla_ft.yml          # inside StyleTTS2/ from styletts2_repo.tgz
```

---

[← All models](../../README.md#-all-11-pipelines) · [🏠 Hugging Face hub](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-hub) · [Collections](https://huggingface.co/collections/EMTIAZZ/bangladeshi-bangla-tts-models-6b0d97175c1b5c9c938d15aa)
