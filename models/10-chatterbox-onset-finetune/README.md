<img src="header.png" alt="10 · Chatterbox onset fine-tune" width="100%">

# 10 · Chatterbox onset fine-tune

[![checkpoints](https://img.shields.io/badge/checkpoints-*--onset-yellow?logo=huggingface)](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-training-checkpoints)

A short continuation that fine-tunes a trained Chatterbox LoRA on **utterance onsets**, where the first
consonant is most often garbled. Every `*-onset` folder and `chatterbox-onset-best-1200` in
[training-checkpoints](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-training-checkpoints) came from this code.

## 🏋️ Run it

Set up the engine and data with [folder 09](../09-chatterbox-vocabulary-study/) first, copy `training/` to
`/workspace/k4246/onset`, then:

```bash
bash /workspace/k4246/onset/run_onset.sh
#   copies the engine to /workspace/cb_onset (the original is untouched) and continues from the selected
#   checkpoint: cross-clip same-speaker prompts, onset unmasked, LR 2e-5, 1,500 steps, checkpoint every 300
python training/retrain/ckpt_to_adapter.py <checkpoint_dir> <out_adapter_dir>   # trainer checkpoint -> PEFT adapter
```

`training/retrain/` is the variant used to retrain the onset stage from a released adapter.

---

[← All models](../../README.md#-all-11-pipelines) · [🏠 Hugging Face hub](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-hub) · [Collections](https://huggingface.co/collections/EMTIAZZ/bangladeshi-bangla-tts-models-6b0d97175c1b5c9c938d15aa)
