<div align="center">

<a href="https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-hub"><img src="docs/assets/banner.png" alt="Bangladeshi Bangla TTS: training and inference code for 11 text-to-speech pipelines, from a CPU-friendly VITS to zero-shot voice cloning" width="100%"></a>

[![Hugging Face downloads](https://img.shields.io/endpoint?url=https%3A%2F%2Femtiazz-hf-stats.pages.dev%2Fapi%2Fdownloads)](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-hub) [![Hugging Face downloads](https://img.shields.io/endpoint?url=https%3A%2F%2Femtiazz-hf-stats.pages.dev%2Fapi%2Fdownloads%3Fperiod%3D30d)](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-hub) [![project page](https://img.shields.io/badge/project%20page-listen-ff69b4?logo=githubpages)](https://emtiaz-ruet.github.io/bangladeshi-bangla-tts-finetuning/) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-hub-yellow?logo=huggingface)](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-hub) [![paper](https://img.shields.io/badge/paper-BanglaBox-b31b1b?logo=arxiv)](https://arxiv.org/abs/2610.09211) [![models](https://img.shields.io/badge/models-9%20released-blue)](https://huggingface.co/collections/EMTIAZZ/bangladeshi-bangla-tts-models-6b0d97175c1b5c9c938d15aa) [![datasets](https://img.shields.io/badge/datasets-300K+%20clips-green)](https://huggingface.co/collections/EMTIAZZ/bangladeshi-bangla-tts-datasets-6b0d9718e2c810a7026a8450) [![demos](https://img.shields.io/badge/demos-4%20live-orange)](https://huggingface.co/collections/EMTIAZZ/bangladeshi-bangla-tts-demos-6b0d9718c36da65b88947689) [![license](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE) [![GitHub stars](https://img.shields.io/github/stars/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning?style=social)](https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/stargazers) [![GitHub forks](https://img.shields.io/github/forks/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning?style=social)](https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/network/members)

[**🔊 Listen in your browser**](https://emtiaz-ruet.github.io/bangladeshi-bangla-tts-finetuning/) · [**🏠 Hub & samples**](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-hub) · [**🧭 Which model?**](#-which-model-should-i-use) · [**🧩 All pipelines**](#-all-11-pipelines) · [**⚡ Quick start**](#-quick-start) · [**📦 Datasets**](#-datasets) · [**🎧 Before / after**](#-before--after-fine-tuning) · [**⭐ Star history**](#-star-history)

</div>

---

## 🧭 Which model should I use?

<p align="center"><a href="#-all-11-pipelines"><img src="docs/assets/which-model.png" alt="Which model should I use? Clone any voice: 01 BanglaBox (recommended), 03 XTTS v2, 02 Chatterbox 888k. Fast, one voice on CPU: 06 VITS (recommended). Expressive speech with emotion tags: 05 Orpheus 3B. Small and stylish: 07 StyleTTS 2, 08 Kokoro-82M. Research: 09 vocabulary study, 10 onset fine-tune, 11 Hindi check." width="100%"></a></p>

<details><summary>Text version (flowchart)</summary>

```mermaid
flowchart TD
  Q{What do you need?} -->|clone any voice| C{GPU available?}
  Q -->|fast, one voice, CPU| V[06 · VITS]
  Q -->|expressive / emotion tags| O[05 · Orpheus 3B]
  Q -->|research on tokenizers| R[09 · 10 · 11 research]
  C -->|yes, best quality| B[01 · BanglaBox]
  C -->|yes, Coqui stack| X[03 · XTTS v2]
  C -->|yes, full fine-tune| F[02 · Chatterbox 888k]
  click B "https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/tree/main/models/01-banglabox-chatterbox-lora"
  click V "https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/tree/main/models/06-vits"
  click O "https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/tree/main/models/05-orpheus-3b-lora"
  click X "https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/tree/main/models/03-xtts-v2"
  click F "https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/tree/main/models/02-chatterbox-full-finetune"
```
</details>

| I want to… | Go to |
|---|---|
| hear the models before installing anything | [🔊 project page](https://emtiaz-ruet.github.io/bangladeshi-bangla-tts-finetuning/) · [🏠 Hugging Face hub](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-hub) · [demos](https://huggingface.co/collections/EMTIAZZ/bangladeshi-bangla-tts-demos-6b0d9718c36da65b88947689) |
| clone a voice in Bangla, best quality | [01 · BanglaBox](models/01-banglabox-chatterbox-lora/) |
| run TTS on a laptop CPU | [06 · VITS](models/06-vits/) |
| train my own model on my data | pick a folder below; each has a **🏋️ Train it yourself** section |
| reproduce the BanglaBox paper | [01](models/01-banglabox-chatterbox-lora/) + [09](models/09-chatterbox-vocabulary-study/) + the [eval set](https://huggingface.co/datasets/EMTIAZZ/banglabox-bangladeshi-bangla-eval) |

## 🧩 All 11 pipelines

| # | Pipeline | Type | Weights on 🤗 | Demo | Trains on | Status |
|---|---|---|---|---|---|---|
| 01 | [**BanglaBox: Chatterbox + LoRA**](models/01-banglabox-chatterbox-lora/) | Voice cloning | [model + code](https://huggingface.co/EMTIAZZ/banglabox-bangladeshi-bangla-tts) · [corpus](https://huggingface.co/datasets/EMTIAZZ/banglabox-bangladeshi-bangla-corpus) · [eval](https://huggingface.co/datasets/EMTIAZZ/banglabox-bangladeshi-bangla-eval) | [▶ demo](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-demo-chatterbox) | GPU pod / Modal | ✅ released · paper |
| 02 | [**Chatterbox full fine-tune (888k)**](models/02-chatterbox-full-finetune/) | Voice cloning | [model](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-chatterbox-888k) | [▶ demo](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-demo-chatterbox) | Modal (H100) | ✅ released |
| 03 | [**XTTS v2**](models/03-xtts-v2/) | Voice cloning | [model](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-xtts-v2) · [checkpoints](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-xtts-v2-checkpoints) | [▶ demo](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-demo-xtts) | Modal (H100) | ✅ released |
| 04 | [**XTTS HiFi-GAN decoder**](models/04-xtts-hifigan-decoder/) | Vocoder | not released | — | Modal (H100) | 🧪 experimental |
| 05 | [**Orpheus 3B LoRA**](models/05-orpheus-3b-lora/) | LLM-based TTS | [high-data](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-orpheus-3b-high-data) · [small-data](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-orpheus-3b-small-data) | [▶ demo](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-demo-orpheus) | Modal (H100) | ✅ released |
| 06 | [**VITS**](models/06-vits/) | Fast, CPU | [model](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-vits) | [▶ demo](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-demo-vits) | Kaggle GPU | ✅ released |
| 07 | [**StyleTTS 2 (Path A)**](models/07-styletts2/) | Expressive | [model](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-styletts2) | — | 1 GPU (fp16) | ✅ released |
| 08 | [**Kokoro-82M (Path B)**](models/08-kokoro-82m/) | Small, fast | [intermediate checkpoints](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-training-checkpoints) | — | GPU pod | 🧪 checkpoints only |
| 09 | [**Chatterbox vocabulary study**](models/09-chatterbox-vocabulary-study/) | Research | [v2/v3 runs](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-training-checkpoints) | — | GPU pod | 🔬 research |
| 10 | [**Chatterbox onset fine-tune**](models/10-chatterbox-onset-finetune/) | Research | [*-onset checkpoints](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-training-checkpoints) | — | GPU pod | 🔬 research |
| 11 | [**Chatterbox Hindi (cross-lingual)**](models/11-chatterbox-hindi-crosslingual/) | Research | [ml-hi-char](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-training-checkpoints) | — | GPU pod | 🔬 research |

Each folder has the same layout:

```
models/NN-name/
├── README.md          quick start · train it yourself · files · notes
├── requirements.txt
├── training/          training scripts (local, GPU pod or Modal)
└── inference/         inference scripts
```

## ⚡ Quick start

<details open><summary><b>Hear Bangla speech in 3 commands (CPU, VITS)</b></summary>

```bash
git clone https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning.git && cd bangladeshi-bangla-tts-finetuning/models/06-vits
pip install -r requirements.txt
python inference/inference.py
```
</details>

<details><summary><b>Clone a voice (GPU, BanglaBox)</b></summary>

```bash
python scripts/download_model.py banglabox --out banglabox
# then follow models/01-banglabox-chatterbox-lora/README.md (3 symlinks + infer.py)
```
</details>

<details><summary><b>Download any model by its short name</b></summary>

```bash
pip install -U huggingface_hub
python scripts/download_model.py --list
python scripts/download_model.py xtts --out xtts-bangla
```
</details>

## 📦 Datasets

| Dataset | Size | Use |
|---|---|---|
| [BanglaBox corpus](https://huggingface.co/datasets/EMTIAZZ/banglabox-bangladeshi-bangla-corpus) | 300,782 clips · 47.8 GB · 7 domains | multi-speaker TTS, voice cloning |
| [Single-speaker set](https://huggingface.co/datasets/EMTIAZZ/bangladeshi-bangla-tts-dataset-part01) | 123,970 clips in 35 parts · 22 kHz | single-speaker TTS (VITS, XTTS) |
| [Speakers](https://huggingface.co/datasets/EMTIAZZ/bangladeshi-bangla-tts-dataset-speakers) | 58,474 clips · 9 speakers · gated | research only |
| [60-voice set](https://huggingface.co/datasets/EMTIAZZ/bangladeshi-bangla-tts-dataset-60voice) | 45,540 synthetic clips · 60 voices | multi-voice experiments |
| [BanglaBox eval set](https://huggingface.co/datasets/EMTIAZZ/banglabox-bangladeshi-bangla-eval) | test sentences, audio, scores, scripts | evaluation |

Data cleaning and normalisation scripts: [`data/preprocessing/`](data/preprocessing/).

## 🎧 Before / after fine-tuning

> 🔊 **[Play every sample in your browser on the project page](https://emtiaz-ruet.github.io/bangladeshi-bangla-tts-finetuning/#listen)**. GitHub cannot play audio inside a README.

The VITS model before and after fine-tuning on Bangladeshi Bangla ([all files](docs/audio-comparisons/)):

| Problem | Sentence | Base | Fine-tuned |
|---|---|---|---|
| 1. Pronunciation | অনুমোদিতভাবে ছুটি নেওয়া শৃঙ্খলাভঙ্গ হিসেবে গণ্য হয়… | [🔊 base](https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/raw/main/docs/audio-comparisons/01-pronunciation/base_model.mp3) | [🔊 fine-tuned](https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/raw/main/docs/audio-comparisons/01-pronunciation/fine_tuned.mp3) |
| 2. Statement vs question tone | তোমার জীবনের এমন একটি ঘটনা কি আছে…? | [🔊 base](https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/raw/main/docs/audio-comparisons/02-question-tone/base_model.mp3) | [🔊 fine-tuned](https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/raw/main/docs/audio-comparisons/02-question-tone/fine_tuned.mp3) |
| 3. Conversational tone | ছুটি গ্রহণের ক্ষেত্রে প্রত্যেক কর্মীরই উচিৎ… | [🔊 base](https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/raw/main/docs/audio-comparisons/03-conversational-tone/base_model.mp3) | [🔊 fine-tuned](https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/raw/main/docs/audio-comparisons/03-conversational-tone/fine_tuned.mp3) |
| 4. Sentence endings | সময়কে সম্মান করো, কারণ একবার হারিয়ে গেলে… | [🔊 base](https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/raw/main/docs/audio-comparisons/04-sentence-endings/base_model.mp3) | [🔊 fine-tuned](https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/raw/main/docs/audio-comparisons/04-sentence-endings/fine_tuned.mp3) |
| 5. Volume consistency | জীবনে সফলতা অর্জন করতে হলে ধৈর্য… | [🔊 base](https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/raw/main/docs/audio-comparisons/05-volume-consistency/base_model.mp3) | [🔊 fine-tuned](https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/raw/main/docs/audio-comparisons/05-volume-consistency/output_100_epoch.mp3) |
| 6. Words cut off | আমি গতকাল বিকেলে যখন বাসা থেকে বেরিয়ে… | [🔊 base](https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/raw/main/docs/audio-comparisons/06-word-cutting/base_model.mp3) | [🔊 fine-tuned](https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/raw/main/docs/audio-comparisons/06-word-cutting/finetuned.mp3) |
| 7. Continuous reading | যেকোনো সিদ্ধান্ত নেওয়ার আগে, চিন্তা করো… | [🔊 base](https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/raw/main/docs/audio-comparisons/07-continuous-reading/base_model.mp3) | [🔊 fine-tuned](https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/raw/main/docs/audio-comparisons/07-continuous-reading/fine_tuned.mp3) |

More samples, including zero-shot voice cloning, are on the [🏠 hub](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-hub).

## 🔁 Built to be reproduced

- **Weights are versioned on Hugging Face**, with verified checkpoint labels (step, epoch, loss) and a
  `MANIFEST.json` of SHA-256 checksums in every main model repo.
- **Pinned dependencies** where they matter (Chatterbox runs: torch 2.6.0, peft 0.17.1, transformers 4.46.3).
- **Every Python file compiles** and every internal link resolves (checked before each release).
- **The original layout** of this repository is kept at tag [`v1-original-layout`](https://github.com/EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning/tree/v1-original-layout).

## 🗺️ How the repository is organised

<p align="center"><img src="docs/assets/repo-map.png" alt="Repository map: GitHub folders (models, data, app, docs, scripts) lead to 11 pipelines grouped by model family (Chatterbox, Coqui, LLM, VITS, StyleTTS 2), which link to Hugging Face models, datasets, demos and the BanglaBox paper." width="100%"></p>

<details><summary><b>Text version</b></summary>

```
├── models/            11 training + inference pipelines (see table above)
├── data/              data cleaning, normalisation, quality checks
├── app/               FastAPI + web front end for the VITS model
├── docs/
│   ├── audio-comparisons/   before/after samples
│   └── research/            model choice, data, experiments, optimisation, deployment notes
└── scripts/           download_model.py
```
</details>

## ⭐ Star history

<a href="https://star-history.com/#EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=emtiaz-ruet/bangladeshi-bangla-tts-finetuning&type=Date&theme=dark">
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=emtiaz-ruet/bangladeshi-bangla-tts-finetuning&type=Date">
    <img alt="Star history of EMTIAZ-RUET/bangladeshi-bangla-tts-finetuning" src="https://api.star-history.com/svg?repos=emtiaz-ruet/bangladeshi-bangla-tts-finetuning&type=Date" width="100%">
  </picture>
</a>

## 📄 Citation

```bibtex
@article{ahmed2026banglabox,
  title   = {BanglaBox: A Phonetically-Balanced Corpus and Data-Efficient Foundation-Model Adaptation for Bangla Text-to-Speech with Zero-Shot Voice Cloning},
  author  = {Ahmed, Emtiaz Uddin and Mahmud, Araf and Hossain, Sajib and Tamiti, Tarikul Islam and Dipto, Sajid Fardin and Barua, Anomadarshi},
  journal = {arXiv preprint arXiv:2610.09211},
  year    = {2026}
}
```

> **Responsible use.** Clone a voice only with the speaker's consent, never impersonate real people, and label generated audio as synthetic.

## 👤 Author

**Emtiaz Uddin Ahmed**, Machine Learning Engineer, Dhaka · [Hugging Face](https://huggingface.co/EMTIAZZ) · [Google Scholar](https://scholar.google.com/citations?user=VrW9A5EAAAAJ) · [LinkedIn](https://linkedin.com/in/emtiazuddinahmed) · emtiaz4546@gmail.com

⭐ If this helps your work, a star helps others find it.
