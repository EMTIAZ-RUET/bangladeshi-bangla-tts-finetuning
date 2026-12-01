<img src="header.png" alt="06 · VITS" width="100%">

# 06 · VITS (fast, runs on CPU)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-vits-yellow?logo=huggingface)](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-vits) [![demo](https://img.shields.io/badge/demo-try%20it-blue)](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-demo-vits) [![Hugging Face downloads](https://img.shields.io/endpoint?url=https%3A%2F%2Femtiazz-hf-stats.pages.dev%2Fapi%2Fdownloads%3Frepo%3Dmodels%2FEMTIAZZ%2Fbangladeshi-bangla-tts-vits)](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-vits)

Single-speaker (female) end-to-end TTS built with Coqui TTS. No separate vocoder, 22,050 Hz output, fast enough
for a CPU. This is the model the [audio comparisons](../../docs/audio-comparisons/) were made with.

## ⚡ Quick start

```bash
pip install -r requirements.txt
python inference/inference.py        # downloads the model, writes output_1_happy.wav and output_2_calm.wav
```

## 🏋️ Train it yourself

[`training/Kaggle_TTS_Training_Guide.md`](training/Kaggle_TTS_Training_Guide.md) explains the Kaggle setup;
[`training/kaggle_tts_training.py`](training/kaggle_tts_training.py) is the training script.
Data preparation lives in [`data/preprocessing/`](../../data/preprocessing/).

---

[← All models](../../README.md#-all-11-pipelines) · [🏠 Hugging Face hub](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-hub) · [Collections](https://huggingface.co/collections/EMTIAZZ/bangladeshi-bangla-tts-models-6b0d97175c1b5c9c938d15aa)
