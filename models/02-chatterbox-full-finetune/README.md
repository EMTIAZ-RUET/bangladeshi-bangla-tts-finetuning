<img src="header.png" alt="02 · Chatterbox full fine-tune (888k)" width="100%">

# 02 · Chatterbox full fine-tune (~888k steps)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-chatterbox--888k-yellow?logo=huggingface)](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-chatterbox-888k) [![demo](https://img.shields.io/badge/demo-try%20it-blue)](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-demo-chatterbox) [![Hugging Face downloads](https://img.shields.io/endpoint?url=https%3A%2F%2Femtiazz-hf-stats.pages.dev%2Fapi%2Fdownloads%3Frepo%3Dmodels%2FEMTIAZZ%2Fbangladeshi-bangla-tts-chatterbox-888k)](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-chatterbox-888k)

The whole Chatterbox T3 model fine-tuned on Bangla (no LoRA) with a Bangla-extended tokenizer, trained on Modal.
Zero-shot voice cloning from a short reference clip; S3Gen and the voice encoder stay frozen.

| | |
|---|---|
| Weights | [EMTIAZZ/bangladeshi-bangla-tts-chatterbox-888k](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-chatterbox-888k): `t3_bangla_888k.safetensors` + `tokenizer.json` |
| Engine | [gokhaneraslan/chatterbox-finetuning](https://github.com/gokhaneraslan/chatterbox-finetuning) |
| Hardware | Modal, H100 80 GB |

## ⚡ Quick start

```bash
huggingface-cli download EMTIAZZ/bangladeshi-bangla-tts-chatterbox-888k --local-dir chatterbox-888k
huggingface-cli download EMTIAZZ/banglabox-bangladeshi-bangla-tts --include "training/*" --local-dir code   # the src/ package
cp inference/inference.py code/training/ && cd code/training
# edit AUDIO_PROMPT and FINETUNED_WEIGHTS at the top of inference.py, then:
python inference.py
```

## 🏋️ Train it yourself

```bash
pip install modal && modal setup
python training/create_bangla_tokenizer.py                 # Bangla grapheme vocabulary for Chatterbox
modal run training/train_bangla_chatterbox_complete.py     # clones the engine, prepares data, trains
# alternative with explicit vocabulary resize + embedding init:
modal run training/finetune_chatterbox_bangla_modal.py
```

Both scripts read audio from the Modal volume `tts-audio-data` and write checkpoints to their own volume
(`bangla-chatterbox-models`, `chatterbox-checkpoints-bangla`). Upload your LJSpeech-style data there first
(`modal volume put tts-audio-data ./wavs /wavs`).

## 📁 Files

| Path | What |
|---|---|
| `training/create_bangla_tokenizer.py` | builds the Bangla-extended grapheme tokenizer |
| `training/train_bangla_chatterbox_complete.py` | end-to-end Modal training with the community engine |
| `training/finetune_chatterbox_bangla_modal.py` | Modal training with vocabulary resize and embedding init |
| `inference/inference.py` | sentence-by-sentence synthesis (temperature 0.3, cfg 0.5, repetition penalty 1.2) |

> **Responsible use.** Clone a voice only with the speaker's consent, never impersonate real people, and label generated audio as synthetic.

---

[← All models](../../README.md#-all-11-pipelines) · [🏠 Hugging Face hub](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-hub) · [Collections](https://huggingface.co/collections/EMTIAZZ/bangladeshi-bangla-tts-models-6b0d97175c1b5c9c938d15aa)
