<img src="header.png" alt="05 · Orpheus 3B LoRA" width="100%">

# 05 · Orpheus 3B + LoRA (LLM-based TTS)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-high--data-yellow?logo=huggingface)](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-orpheus-3b-high-data) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-small--data-yellow?logo=huggingface)](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-orpheus-3b-small-data) [![Hugging Face downloads](https://img.shields.io/endpoint?url=https%3A%2F%2Femtiazz-hf-stats.pages.dev%2Fapi%2Fdownloads%3Frepo%3Dmodels%2FEMTIAZZ%2Fbangladeshi-bangla-tts-orpheus-3b-high-data%2Cmodels%2FEMTIAZZ%2Fbangladeshi-bangla-tts-orpheus-3b-small-data)](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-orpheus-3b-high-data)

LoRA adapters that teach [Orpheus 3B](https://huggingface.co/canopylabs/orpheus-3b-0.1-pretrained), a Llama-based
model that emits SNAC audio tokens, to speak Bangla. Emotion tags like `<laugh>` and `<sigh>` still work.

| Release | Data | Stopped at |
|---|---|---|
| [high-data](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-orpheus-3b-high-data) | ~99,000 clips (several speakers) | step 30,000 of 206,400 planned |
| [small-data](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-orpheus-3b-small-data) | ~39,000 clips (one speaker) | step 4,500 of 97,750 planned |

## ⚡ Quick start

The base model is gated: request access on its page, then `huggingface-cli login`.

```bash
pip install torch torchaudio transformers peft snac soundfile huggingface_hub
python inference/inference.py                    # writes output_1_happy.wav, output_2_calm.wav (24 kHz)
python inference/inference_checkpoint.py         # try a specific intermediate checkpoint
```

## 🏋️ Train it yourself

```bash
pip install modal && modal setup
modal run training/finetune_orpheus_modal.py     # Unsloth LoRA, single H100, runs detached
```

Tokenises audio with batched SNAC, then trains LoRA on the combined data from the Modal volumes
`adiba-all-data` and `xtts-finetune-data`; checkpoints go to `orphius-finetuning-abida-all`.

---

[← All models](../../README.md#-all-11-pipelines) · [🏠 Hugging Face hub](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-hub) · [Collections](https://huggingface.co/collections/EMTIAZZ/bangladeshi-bangla-tts-models-6b0d97175c1b5c9c938d15aa)
