<img src="header.png" alt="09 · Chatterbox vocabulary study" width="100%">

# 09 · Chatterbox vocabulary study (LoRA trainer)

[![checkpoints](https://img.shields.io/badge/checkpoints-v2%20/%20v3%20runs-yellow?logo=huggingface)](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-training-checkpoints)

Which tokenizer helps Chatterbox learn Bangla best? This folder trains LoRA adapters on Chatterbox T3 with
different vocabularies and initialisations, all on the same data and settings. It is also the **LoRA trainer**
used to reproduce the [BanglaBox](../01-banglabox-chatterbox-lora/) adapter.

| Run | Vocabulary | Initialisation of new token rows |
|---|---|---|
| `T25` | 2,530 (characters) | centroid |
| `T46` | 4,246 | centroid |
| `T46C` | 4,246 | compositional, from the released 2,530 model |
| `T46CT` | 4,246 | compositional, from T25 `checkpoint-10000` |
| `T46K` | 4,246 | characters copied from T25, multi-character units at the centroid |
| `K100` / `K300` | characters + 100 / 300 subwords | centroid |

Each run has seeds (`-s3`, `-s7`, `-s42`); every checkpoint is in [training-checkpoints](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-training-checkpoints) (`v2-*`, `v3-*`).

## 🏋️ Run it

On a CUDA pod, copy `training/` to `/workspace/k4246` (the scripts use that path), then:

```bash
bash /workspace/k4246/pod_setup.sh
#   clones the Chatterbox fine-tuning engine (pinned commit) to /workspace/chatterbox-finetuning,
#   installs torch 2.6.0 / peft 0.17.1 / transformers 4.46.3, downloads the BanglaBox base models
#   (sha256-checked), and installs the 4,246 tokenizer, config.py and train.py into the engine
cd /workspace/chatterbox-finetuning
python make_ljspeech_bangla.py --metadata metadata.csv --audio-root wavs --out-dir MyTTSDataset
python preflight_text.py
python train.py          # LoRA r 96, alpha 192 (see config.py)
```

For training data, export the [BanglaBox corpus](https://huggingface.co/datasets/EMTIAZZ/banglabox-bangladeshi-bangla-corpus) to
`metadata.csv` + `wavs/` (folder 01 has the snippet). Score checkpoints with `scripts/score_released.py` from the
[BanglaBox eval set](https://huggingface.co/datasets/EMTIAZZ/banglabox-bangladeshi-bangla-eval).

| Other files | What |
|---|---|
| `v2/make_config.py`, `v2/train_v2.py` | config and trainer for each condition in the table |
| `v2/comp_init_build.py` | builds the compositional initialisations (`T46C`, `T46CT`) |
| `v2/convert.py` | converts trainer checkpoints to PEFT adapters |
| `upload_ckpts.py` | optional: uploads checkpoints to a Hugging Face repo (set `REPO` to your own) |

---

[← All models](../../README.md#-all-11-pipelines) · [🏠 Hugging Face hub](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-hub) · [Collections](https://huggingface.co/collections/EMTIAZZ/bangladeshi-bangla-tts-models-6b0d97175c1b5c9c938d15aa)
