<img src="header.png" alt="01 · BanglaBox: Chatterbox + LoRA" width="100%">

# 01 · BanglaBox: Chatterbox + LoRA (paper model)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-model%20+%20code-yellow?logo=huggingface)](https://huggingface.co/EMTIAZZ/banglabox-bangladeshi-bangla-tts) [![paper](https://img.shields.io/badge/paper-arXiv%202610.09211-b31b1b?logo=arxiv)](https://arxiv.org/abs/2610.09211) [![demo](https://img.shields.io/badge/demo-try%20it-blue)](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-demo-chatterbox) [![corpus](https://img.shields.io/badge/corpus-300,782%20clips-green)](https://huggingface.co/datasets/EMTIAZZ/banglabox-bangladeshi-bangla-corpus)

Zero-shot **voice-cloning** TTS for Bangladeshi Bangla. Resemble AI's Chatterbox T3 is adapted with a LoRA
adapter (r 96, alpha 192), a Bangla-extended tokenizer (2,530 tokens, 75 Bangla) warm-started from Devanagari,
and a two-grapheme repair. This folder is the code behind the paper
[*BanglaBox*](https://arxiv.org/abs/2610.09211).

| | |
|---|---|
| Weights | [EMTIAZZ/banglabox-bangladeshi-bangla-tts](https://huggingface.co/EMTIAZZ/banglabox-bangladeshi-bangla-tts) (adapter `checkpoint-14385-fixedALL`, 3 epochs) |
| Data | [BanglaBox corpus](https://huggingface.co/datasets/EMTIAZZ/banglabox-bangladeshi-bangla-corpus): 300,782 clips, 7 domains, 47.8 GB |
| Results | 2.4% CER on a 7-category stress set (0.7% on complex juktakkhor), recomputable from the [eval set](https://huggingface.co/datasets/EMTIAZZ/banglabox-bangladeshi-bangla-eval) |
| Hardware | one CUDA GPU (24 GB+); an H100 was used |

## ⚡ Quick start: generate speech

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download EMTIAZZ/banglabox-bangladeshi-bangla-tts --local-dir banglabox
cd banglabox
ln -s ../pretrained_models inference/pretrained_models
ln -s ../checkpoint/adapter inference/adapter
ln -s ../voices inference/voices
cd inference && pip install -r requirements.txt
python infer.py --text "ঢাকা বাংলাদেশের রাজধানী।" --ref voices/reference_merged.wav --out out.wav
```

The same code is in [`inference/`](inference/) here; the weights live on Hugging Face.

## 🏋️ Train it yourself

<details open><summary><b>1. Extend the tokenizer and warm-start the new rows</b> (<code>training/lora_recipe/</code>)</summary>

[`training/lora_recipe/PROCESS.md`](training/lora_recipe/PROCESS.md) is the full, verified recipe. In short:

```bash
bash training/lora_recipe/setup_pod.sh                       # clone the Chatterbox fine-tuning engine + deps
python training/lora_recipe/scripts/make_ljspeech_bangla.py   # corpus -> LJSpeech layout
python training/lora_recipe/scripts/validate_dataset.py
python training/lora_recipe/scripts/extend_tokenizer_bangla.py   # adds 75 Bangla tokens (raw + NFKD forms)
python training/lora_recipe/scripts/bangla_warmstart.py          # 74/75 rows from Devanagari, 1 mean-init
```
</details>

<details><summary><b>2. Fine-tune T3 with LoRA</b> (<code>training/</code>)</summary>

```bash
cd training && pip install -r requirements.txt
# src/config.py: set new_vocab_size = 2530 and your csv_path / wav_dir
python train.py            # or: modal run train_modal.py
```

The released adapter used these LoRA settings ([`configs/adapter_config.json`](configs/adapter_config.json)):
`r=96, lora_alpha=192, lora_dropout=0.05`, target modules `q,k,v,o,gate,up,down_proj`, and
`text_emb` + `text_head` trained in full. `training/train.py` fine-tunes T3 without LoRA, so wrap T3 with
`peft.get_peft_model` using these settings to reproduce the adapter exactly; the LoRA trainer in
[`09-chatterbox-vocabulary-study`](../09-chatterbox-vocabulary-study/) does this.
</details>

<details><summary><b>3. Repair two under-trained graphemes</b></summary>

`ঢ` copies the embedding of `ধ`; `খ` uses `ক` plus 1.6 × a voiceless-aspiration vector
([`configs/grapheme_remap.json`](configs/grapheme_remap.json), [`inference/fix_bangla_graphemes.py`](inference/fix_bangla_graphemes.py)).
</details>

<details><summary><b>4. Score it</b></summary>

```bash
huggingface-cli download EMTIAZZ/banglabox-bangladeshi-bangla-eval --repo-type dataset --local-dir banglaeval
python banglaeval/scripts/score_released.py --wavs banglaeval/stress_set/audio \
    --manifest banglaeval/stress_set/manifest.tsv --reference voices/reference_merged.wav --out scores.csv
```
</details>

## 📁 Files

| Path | What |
|---|---|
| `inference/infer.py` | BanglaTTS class + CLI (temperature 0.5, repetition penalty 1.5, min_p 0.05, cfg 0.5) |
| `inference/bn_norm.py` | Bangla text normalisation (`for_tts`, `for_cer`) |
| `training/train.py`, `train_modal.py` | Hugging Face Trainer entry points (local / Modal) |
| `training/src/config.py` | paths and hyper-parameters (LR 5e-6 cosine, effective batch 24) |
| `training/lora_recipe/` | tokenizer extension, Brahmic warm-start, dataset tools, pod setup |
| `configs/` | LoRA config and grapheme remap of the released adapter |

> **Responsible use.** Clone a voice only with the speaker's consent, never impersonate real people, and label generated audio as synthetic.

---

[← All models](../../README.md#-all-11-pipelines) · [🏠 Hugging Face hub](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-hub) · [Collections](https://huggingface.co/collections/EMTIAZZ/bangladeshi-bangla-tts-models-6b0d97175c1b5c9c938d15aa)
