<img src="header.png" alt="11 · Chatterbox Hindi (cross-lingual)" width="100%">

# 11 · Chatterbox Hindi cross-lingual check

[![checkpoints](https://img.shields.io/badge/checkpoints-ml--hi--char-yellow?logo=huggingface)](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-training-checkpoints)

Does the Bangla recipe transfer to another Brahmic script? This trains a Hindi character-level LoRA with the same
code (5,000 steps, then retrained for 10,000 steps): `ml-hi-char/` and `ml-hi-char_s10000/` in
[training-checkpoints](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-training-checkpoints).

## 🏋️ Run it

Set up [folder 09](../09-chatterbox-vocabulary-study/) and [folder 10](../10-chatterbox-onset-finetune/) on the
pod first (this script reuses their `config.py`, `train.py`, `make_config.py` and `dataset_onset.py`), copy
`training/` to `/workspace/k4246/v4`, then:

```bash
bash /workspace/k4246/v4/run_lang.sh hi pilot     # character model + human floor only (go/no-go check)
bash /workspace/k4246/v4/run_lang.sh hi           # full run
STEPS=10000 bash /workspace/k4246/v4/run_lang.sh hi    # the 10,000-step variant (ml-hi-char_s10000)
```

The chain is `prep_ml.py` (FLEURS data) → `build_tok_ml.py` (tokenizer) → `comp_init_ml.py` → `train_ml.py`, then
`gen_ml.py` / `score_ml.py` (CER + SECS on FLEURS test) and `drift_ml.py`. It reads a Hugging Face token from
`/workspace/.hf_token` and uploads results; change `repo_id` in `run_lang.sh` to your own repo.

---

[← All models](../../README.md#-all-11-pipelines) · [🏠 Hugging Face hub](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-hub) · [Collections](https://huggingface.co/collections/EMTIAZZ/bangladeshi-bangla-tts-models-6b0d97175c1b5c9c938d15aa)
