<img src="header.png" alt="04 · XTTS HiFi-GAN decoder" width="100%">

# 04 · XTTS HiFi-GAN decoder fine-tune (experimental)

[![status](https://img.shields.io/badge/status-experimental-orange)](#) [![base](https://img.shields.io/badge/base-XTTS%20checkpoint%20406000-yellow?logo=huggingface)](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-xtts-v2-checkpoints)

Fine-tunes the HiFi-GAN decoder of XTTS v2 on Bangla, using latents and speaker embeddings produced by the
trained GPT (`checkpoint_406000.pth` from [03-xtts-v2](../03-xtts-v2/)). **No weights from this run are
released**; the script is here so the full XTTS pipeline can be reproduced.

## 🏋️ Run it

```bash
pip install modal && modal setup
modal run training/train_hifigan_modal.py --action train --checkpoint checkpoint_406000.pth
```

1. Generates GPT latents and speaker embeddings for every clip.
2. Trains the HiFi-GAN decoder on them at 24 kHz (H100, 10 epochs by default).

Reads from the Modal volumes `xtts-bangla-volume` and `xtts-finetune-data`.

---

[← All models](../../README.md#-all-11-pipelines) · [🏠 Hugging Face hub](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-hub) · [Collections](https://huggingface.co/collections/EMTIAZZ/bangladeshi-bangla-tts-models-6b0d97175c1b5c9c938d15aa)
