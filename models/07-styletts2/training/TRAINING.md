# Training Bangla TTS on the StyleTTS 2 (Kokoro) base — step by step

Kokoro-82M *is* a StyleTTS 2 model. Since Kokoro ships no training code, we fine-tune the
underlying **StyleTTS 2** from its public LibriTTS checkpoint, then (optionally) convert the result
to a Kokoro-style voicepack. Your **~400 hours, multi-speaker** dataset is well above what's needed —
quality and transcript accuracy matter far more than raw hours.

See `RESEARCH-kokoro-bangla-finetuning.md` for the full background/feasibility writeup.

---

## 0. Prerequisites

```bash
# system: espeak-ng provides Bangla G2P
brew install espeak-ng                 # macOS   (Linux: sudo apt-get install -y espeak-ng)
espeak-ng -v bn "আমি বাংলায় কথা বলি" --ipa   # sanity check — should print IPA

# python deps for data prep
pip install -r requirements.txt
```

A CUDA GPU is required for training (data prep runs on CPU). 16 GB VRAM works at `batch_size: 4–8`;
24–80 GB lets you raise it.

---

## 1. Prepare the dataset

Your data should be **text↔audio pairs**, each clip ideally 1–15 s, clean speech, transcript matching
the audio exactly. Put it in a metadata file (pipe-delimited, speaker optional):

```
wavs/spk01_0001.wav|আমি বাংলায় কথা বলি|spk01
wavs/spk02_0001.wav|আজ আবহাওয়া খুব সুন্দর|spk02
```

Run prep (resample → 24 kHz, phonemize with espeak `bn`, build filelists):

```bash
python scripts/prepare_dataset.py \
    --metadata /path/to/metadata.csv \
    --audio-root /path/to/audio_root \
    --out-dir Data \
    --val-size 300 --workers 8 --trim-silence
```

Produces `Data/wavs/`, `Data/train_list.txt`, `Data/val_list.txt`, `Data/OOD_texts.txt`,
`Data/speakers.json`. It also prints your **total usable hours** and **speaker count**.

---

## 2. Audit phonemes — set `n_token` (do not skip)

StyleTTS 2's default symbol table is English-IPA and **silently drops** any Bangla phoneme it doesn't
know. Find out what's missing:

```bash
python scripts/audit_phonemes.py Data/train_list.txt Data/val_list.txt
```

It prints (a) the missing characters, (b) the exact `n_token` to set, and (c) a one-line patch for
StyleTTS2's `text_utils.py`. **Apply both** before training: extend `_letters_ipa`, and set the new
`n_token` in `configs/config_bangla_ft.yml`. Changing these after training starts forces a restart.

---

## 3. Get StyleTTS 2 + the base checkpoint

```bash
git clone https://github.com/yl4579/StyleTTS2.git
cd StyleTTS2
pip install -r requirements.txt        # StyleTTS2's own deps (torch, etc.)

# Base checkpoint (transfer learning starting point):
#   download from  huggingface.co/yl4579/StyleTTS2-LibriTTS
#   -> place at    Models/LibriTTS/epochs_2nd_00020.pth   (verify the exact filename)
# The repo's Utils/ already contains JDC (F0), ASR, and PLBERT models.
```

Then wire in your files:

```bash
cp -r /path/to/kokoro-82m-finetuning/Data            ./Data
cp /path/to/kokoro-82m-finetuning/configs/config_bangla_ft.yml ./Configs/
# apply the text_utils.py phoneme patch from step 2
```

### PL-BERT note (quality lever)
The bundled PL-BERT is **English**. It will train and produce intelligible Bangla, but for best
naturalness use a **multilingual PL-BERT** (search HF for `multilingual PL-BERT`, e.g. papercup's),
point `PLBERT_dir` at it, and confirm Bangla coverage. Start with English to get a baseline working,
then upgrade.

---

## 4. Train (two stages)

StyleTTS 2 trains in two stages; the accelerate launcher handles both per the config:

```bash
# first stage (acoustic model)
accelerate launch train_first.py  --config_path ./Configs/config_bangla_ft.yml

# second stage (style diffusion + SLM adversarial) — uses first-stage output
accelerate launch train_second.py --config_path ./Configs/config_bangla_ft.yml
```

Tips:
- Watch `Models/Bangla/` for checkpoints and the validation audio samples logged each epoch.
- OOM → lower `batch_size` and/or `max_len`. Underused GPU → raise `batch_size`.
- With 400 h, `epochs_1st: 30 / epochs_2nd: 20` is a reasonable start; judge by val samples, not just loss.
- Multi-speaker is already enabled (`multispeaker: true`); each clip's speaker id comes from the filelist.

---

## 5. Inference / picking a voice

Use StyleTTS 2's inference (see the repo's `Demo/` notebooks). For Bangla input, phonemize the same
way as training (espeak `bn`) before feeding the model. In a multi-speaker model you select a voice by
providing a reference clip / style vector from the speaker you want.

### Optional: Kokoro-style voicepack
To use the result through Kokoro's runtime, extract a fixed style vector per speaker into a Kokoro
voicepack tensor. The community German recipe (`semidark/kokoro-deutsch`, aka kikiri-tts) documents
this `dataset prep → stage 1 → stage 2 → voicepack extraction` flow end-to-end and is the best
reference to adapt.

---

## Gotchas checklist
- [ ] `espeak-ng -v bn` actually outputs IPA (not English fallback).
- [ ] `n_token` in the config matches `audit_phonemes.py`, and `text_utils.py` was patched.
- [ ] `root_path` points at the **24 kHz** wavs from step 1 (not your originals).
- [ ] Transcripts genuinely match the audio — mismatches are the #1 cause of bad TTS.
- [ ] Base checkpoint path/filename is correct.
- [ ] No source has published a *completed* Bangla StyleTTS2/Kokoro model yet — expect iteration on
      G2P quality. De-risk by listening to val samples early.
```
