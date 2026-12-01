<img src="header.png" alt="03 · XTTS v2" width="100%">

# 03 · XTTS v2 (voice cloning)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-xtts--v2-yellow?logo=huggingface)](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-xtts-v2) [![checkpoints](https://img.shields.io/badge/checkpoints-5%20steps-yellow?logo=huggingface)](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-xtts-v2-checkpoints) [![demo](https://img.shields.io/badge/demo-try%20it-blue)](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-demo-xtts) [![Hugging Face downloads](https://img.shields.io/endpoint?url=https%3A%2F%2Femtiazz-hf-stats.pages.dev%2Fapi%2Fdownloads%3Frepo%3Dmodels%2FEMTIAZZ%2Fbangladeshi-bangla-tts-xtts-v2%2Cmodels%2FEMTIAZZ%2Fbangladeshi-bangla-tts-xtts-v2-checkpoints)](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-xtts-v2)

Coqui XTTS v2 fine-tuned for Bangla: give it 6–12 seconds of reference audio and it speaks Bangla in that voice.

| | |
|---|---|
| Released model | `model.pth`: step **406,521**, epoch 9, eval loss **2.176** (recommended) |
| Continued run | `best_model_496577.pth`: step 496,577, eval loss 2.234 (made by stage 2 below) |
| Framework | Coqui TTS 0.22.0 |
| Hardware | Modal, H100 |

## ⚡ Quick start

```bash
pip install TTS==0.22.0 torch torchaudio soundfile huggingface_hub
huggingface-cli download EMTIAZZ/bangladeshi-bangla-tts-xtts-v2 --local-dir xtts-bangla
python inference/inference.py --model_dir xtts-bangla --text "আমি বাংলায় কথা বলতে পারি।" --output out.wav
python inference/inference.py --model_dir xtts-bangla --ref_audio my_voice.wav --text "..." --output cloned.wav
```

## 🏋️ Train it yourself

The released model came from two stages:

```mermaid
flowchart LR
  A[XTTS v2 pretrained] -->|01_train_from_pretrained_modal.py<br/>extend vocab · DVAE · GPT| B[checkpoint 406,521<br/>released model.pth]
  B -->|02_continue_gpt_combined_modal.py<br/>combined dataset| C[best_model_496577.pth]
```

```bash
pip install modal && modal setup
python training/prepare_xtts_dataset.py                                   # metadata_train.csv / metadata_eval.csv
modal run training/01_train_from_pretrained_modal.py --step all --epochs-gpt 20 --batch-size-gpt 8
modal run training/02_continue_gpt_combined_modal.py --action train       # optional continuation
```

Data and checkpoints live on Modal volumes (`xtts-bangla-volume`, `xtts-finetune-data`,
`xtts-gpt-combined-checkpoints`). [`training/XTTS_Finetuning_Pipeline.ipynb`](training/XTTS_Finetuning_Pipeline.ipynb)
walks through the same pipeline in a notebook.

## 📁 Files

| Path | What |
|---|---|
| `training/01_train_from_pretrained_modal.py` | stage 1: vocabulary extension, DVAE (optional), GPT training |
| `training/02_continue_gpt_combined_modal.py` | stage 2: continue GPT training on the combined dataset |
| `training/prepare_xtts_dataset.py` | build XTTS train/eval metadata |
| `training/XTTS_Finetuning_Pipeline.ipynb` | notebook version |
| `inference/inference.py` | CLI: `--text`, `--ref_audio`, `--output`, `--device`, `--model_dir` |

XTTS v2 weights are under the Coqui Public Model License (non-commercial).

> **Responsible use.** Clone a voice only with the speaker's consent, never impersonate real people, and label generated audio as synthetic.

---

[← All models](../../README.md#-all-11-pipelines) · [🏠 Hugging Face hub](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-hub) · [Collections](https://huggingface.co/collections/EMTIAZZ/bangladeshi-bangla-tts-models-6b0d97175c1b5c9c938d15aa)
