<img src="header.png" alt="08 · Kokoro-82M (Path B)" width="100%">

# 08 · Kokoro-82M (Path B: fine-tune Kokoro itself)

[![base](https://img.shields.io/badge/base-Kokoro--82M-yellow?logo=huggingface)](https://huggingface.co/hexgrad/Kokoro-82M) [![checkpoints](https://img.shields.io/badge/checkpoints-kokoro--*-yellow?logo=huggingface)](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-training-checkpoints)

Fine-tunes the real **Kokoro-82M** weights (ISTFTNet decoder, no diffusion) on Bangla and produces a voicepack
for the official `kokoro` library. Built on the community recipe
[semidark/kikiri-tts](https://github.com/semidark/kikiri-tts), adapted for Bangla.
[`training/PROCESS.md`](training/PROCESS.md) documents every step.

## 🏋️ Run it

```bash
bash training/setup_pod.sh                                   # CUDA pod bootstrap (aux models from Hugging Face)
python training/scripts/audit_bangla_phonemes.py             # check espeak-bn output vs Kokoro's 178-token vocab
python training/scripts/format_bangla_dataset.py && python training/scripts/make_bangla_lists.py
bash training/train.sh                                       # stage 1 + stage 2
python training/scripts/extract_voicepack.py                 # -> Kokoro voicepack
python inference/test_inference_bangla.py
```

Intermediate checkpoints from this work are in the `kokoro-*` folders of
[bangladeshi-bangla-tts-training-checkpoints](https://huggingface.co/EMTIAZZ/bangladeshi-bangla-tts-training-checkpoints).

---

[← All models](../../README.md#-all-11-pipelines) · [🏠 Hugging Face hub](https://huggingface.co/spaces/EMTIAZZ/bangladeshi-bangla-tts-hub) · [Collections](https://huggingface.co/collections/EMTIAZZ/bangladeshi-bangla-tts-models-6b0d97175c1b5c9c938d15aa)
