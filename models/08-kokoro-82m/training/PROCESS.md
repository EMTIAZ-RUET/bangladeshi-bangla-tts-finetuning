# Fine-tuning Kokoro-82M for Bangla — full process

This folder fine-tunes the **actual Kokoro-82M** weights on Bangla and produces a
**voicepack usable in the official `kokoro` inference library** (KModel/KPipeline).

It is built on the validated community recipe **[semidark/kikiri-tts](https://github.com/semidark/kikiri-tts)**
(which did this for German), adapted for Bangla and wired to **reuse our existing
245 h dataset, espeak-`bn` G2P, and the aux models we already uploaded to HF**.

> **Path A vs Path B.** Our earlier finetune (project root) was *Path A*: finetune the raw
> StyleTTS2 **LibriTTS** checkpoint → a StyleTTS2 model (HiFiGAN decoder). This folder is
> *Path B*: finetune **Kokoro-82M** itself (ISTFTNet decoder, no diffusion) → a real Kokoro
> voicepack. Different decoder, different token indices, different output artifact.

---

## 0. What's in this folder

```
kokoro_ft/
├── PROCESS.md                       ← this file
├── setup_pod.sh                     ← one-shot bootstrap on a CUDA pod
├── train.sh                         ← runs Stage 1 + Stage 2
├── kokoro_symbols.py                ← Kokoro's EXACT 178-token vocab (index-correct)
├── configs/
│   └── config_bangla_kokoro_ft.yml  ← Bangla config (ISTFTNet, our paths)
└── scripts/
    ├── audit_bangla_phonemes.py     ← check espeak-bn output vs Kokoro vocab (run FIRST)
    ├── format_bangla_dataset.py     ← our text-audio pairs → dataset/audio + metadata/phonemes
    ├── make_bangla_lists.py         ← train/val lists + Bangla OOD texts
    ├── convert_weights.py           ← Kokoro-82M .pth → StyleTTS2-trainable kokoro_base.pth
    ├── extract_voicepack.py         ← trained checkpoint → voicepack .pt  (verbatim from kikiri)
    └── test_inference_bangla.py     ← synthesize Bangla via KModel + espeak-bn
```

The **training engine** (patched `StyleTTS2` + `kokoro` packages, plus `train_first.py`/
`train_second.py`) is cloned by `setup_pod.sh` from kikiri-tts — we don't fork it, we drive it.

---

## 1. Prerequisites / hardware

| Item | Value |
|---|---|
| GPU | 10 GB+ VRAM. A100 80 GB → `batch_size: 16`. 12 GB → `batch_size: 4`. |
| Blackwell (RTX 5090) | needs a **CUDA 12.8** PyTorch image (`runpod/pytorch:2.8.0-...-cuda12.8.1-...`) |
| System | `espeak-ng`, `libsndfile1` (installed by setup) |
| HF token | only needed to upload; the aux models are in the public repo (`EMTIAZZ/bangladeshi-bangla-tts-styletts2`) |

---

## 2. Provision + bootstrap

```bash
# on your Mac: copy this folder to the pod
scp -r kokoro_ft root@<pod-ip>:/workspace/

# on the pod:
cd /workspace/kokoro_ft
export HF_TOKEN=hf_xxx
bash setup_pod.sh
```

`setup_pod.sh` clones the engine, installs deps, wires our scripts/config/symbols in,
builds `monotonic_align`, pulls the aux models (ASR/JDC/PLBERT) into `StyleTTS2/Utils`,
and converts the Kokoro-82M base weights → `training/kokoro_base.pth` (+ `training/config.json`).

Everything below runs from the **kikiri-tts clone** (`/workspace/kikiri-tts`).

---

## 3. Dataset (reuse our existing Bangla data)

Point at the same metadata we already prepared (`metadata_train.csv`: `audio|text|speaker`)
and the wavs.

```bash
cd /workspace/kikiri-tts

# 3a. AUDIT first (validate-everything): which espeak-bn phonemes are OOV vs Kokoro's 178?
python scripts/audit_bangla_phonemes.py \
    --metadata /workspace/downloaded_dataset/metadata_train.csv --sample 3000
#   → if it reports OOV chars, add them to FIXUPS in scripts/format_bangla_dataset.py
#     (remap to the nearest Kokoro phoneme, or '' to drop). Nasal ̃ is IN-vocab here — keep it.

# 3b. FORMAT → dataset/audio/<speaker>/*.wav (24k mono 16-bit) + metadata.csv + phonemes.csv
python scripts/format_bangla_dataset.py \
    --metadata /workspace/downloaded_dataset/metadata_train.csv \
    --audio-root /workspace/downloaded_dataset \
    --out-dir ./dataset --speaker bn_speaker0 --workers 16

# 3c. LISTS → training/train_list.txt, val_list.txt, OOD_texts.txt (Bangla)
python scripts/make_bangla_lists.py --dataset ./dataset --out ./training --val-ratio 0.02
```

Format of each train/val line (StyleTTS2): `speaker/clip.wav|IPA_phonemes|speaker`.

---

## 4. Verify before spending GPU hours

```bash
python scripts/prepare_training.py verify        # kikiri's checker: lists, base weights, vocab
# expect: symbols=178, base weights OK, "all symbols in Kokoro vocab" (or a small known OOV set)
```

The Kokoro symbol map is already in place (`StyleTTS2/kokoro_symbols.py`); the fork's
`text_utils.py` and `meldataset.py` already `from kokoro_symbols import symbols, dicts, TextCleaner`.

---

## 5. Smoke test (2 steps, then Ctrl-C)

Launch Stage 1 and confirm **finite** losses in the first steps, then kill it:

| Loss | Healthy first step |
|---|---|
| Mel | 0.8–1.5 (drops fast) |
| Gen | 3–6 |
| Disc | 4–6 |
| Mono | 0.01–0.1 |

**Any NaN in Mel = symbol-mapping problem** (wrong `kokoro_symbols.py` wiring).

---

## 6. Train (two stages)

```bash
bash train.sh          # Stage 1 (acoustic) then Stage 2 (prosody + SLM adversarial)
```

- **Stage 1** (`train_first.py`): Mel loss 0.8 → ~0.25 over ~10 epochs. Checkpoints in
  `StyleTTS2/logs/kokoro-bangla/epoch_1st_*.pth`.
- **Stage 2** (`train_second.py`): **must START at Mel ~0.43** (weights loaded correctly),
  NOT ~7.5 (random init). SLM adversarial joins at `joint_epoch: 3`. Checkpoints
  `epoch_2nd_*.pth`.

Monitor with TensorBoard on `StyleTTS2/logs/kokoro-bangla/`.

---

## 7. Extract voicepack

Recommended after Stage 2: take `style_encoder` from a Stage-1 checkpoint (Stage 2 can
drift it) and `predictor_encoder` from the Stage-2 checkpoint.

```bash
python scripts/extract_voicepack.py \
    --model StyleTTS2/logs/kokoro-bangla/epoch_2nd_00009.pth \
    --style-encoder-model StyleTTS2/logs/kokoro-bangla/epoch_1st_00009.pth \
    --audio-dir dataset/audio/bn_speaker0 \
    --output voices/bn_speaker0.pt
# voicepack shape: [510, 1, 256]  (128 timbre + 128 prosody)
```

---

## 8. Test inference (Bangla)

```bash
python scripts/test_inference_bangla.py \
    --checkpoint StyleTTS2/logs/kokoro-bangla/epoch_2nd_00009.pth \
    --voicepack voices/bn_speaker0.pt \
    --config training/config.json \
    --output-dir test_output/ --speed 1.0
#   --speed 0.9  → slower / clearer (the same articulation lever we used before)
```

Bangla isn't a native KPipeline language, so this feeds espeak-`bn` phonemes straight to
`KModel` and indexes the voicepack by phoneme length — exactly what KPipeline does internally.

---

## 9. Use it in the official `kokoro` library

`test_inference_bangla.py --checkpoint ...` writes a KModel-format file
(`test_output/kokoro_bangla_converted.pth`). Load it + the voicepack:

```python
import torch
from kokoro import KModel
from misaki import espeak

kmodel = KModel(repo_id="hexgrad/Kokoro-82M",
                config="training/config.json",
                model="test_output/kokoro_bangla_converted.pth").eval()
voice = torch.load("voices/bn_speaker0.pt")          # [510,1,256]
g2p   = espeak.EspeakG2P(language="bn")

ps, _ = g2p("আপনি কেমন আছেন?")
ps = ps[:510]
audio = kmodel(ps, voice[len(ps)-1], speed=1.0)      # 24 kHz float waveform
```

---

## 10. Key gotchas (why this differs from Path A)

1. **ISTFTNet, not HiFiGAN.** Kokoro's decoder is ISTFTNet (`upsample_rates [10,6]`,
   `gen_istft_n_fft 20`). The config must match or the base weights won't load.
2. **Token indices differ.** Kokoro's 178 tokens use *different indices* than default
   StyleTTS2. `kokoro_symbols.py` provides Kokoro's exact mapping — without it, embeddings
   are silently scrambled (training "runs" but output is garbage).
3. **Config top-level keys.** `train_first/second.py` read `batch_size`, `epochs_1st/2nd`,
   `pretrained_model`, `load_only_params` from the **top level**, not a nested `training:`
   block. Ours are top-level.
4. **`load_only_params: true`.** Kokoro has no diffusion/SLM weights; strict=False loading
   lets those modules start fresh. `diff_epoch: 999` + `lambda_diff: 0` keep diffusion off.
5. **Stage-2 Mel starts ~0.43.** If it starts ~7.5, weights didn't load — stop and fix.
6. **weight_norm API.** The kikiri StyleTTS2 fork uses `torch.nn.utils.parametrizations`
   (new API) so trained keys match Kokoro's KModel. Use the fork, not vanilla yl4579.
7. **Bangla OOD texts.** Stage-2 SLM adversarial uses `OOD_texts.txt`; we generate *Bangla*
   ones (`make_bangla_lists.py`) — never leave the German defaults in.

---

## 11. What we reuse from earlier work

- **Dataset** (`metadata_train.csv` + wavs, ~245 h) — re-phonemized for Kokoro vocab.
- **Aux models** — `styletts2_aux.tar.gz` (ASR/JDC/English-PLBERT) from
  `EMTIAZZ/bangladeshi-bangla-tts-styletts2` (same models kikiri needs).
- **espeak-`bn` G2P + 178-vocab discipline** — proven in Path A.

## 12. Rough cost

Two stages × ~10 epochs on ~245 h. On an A100 80 GB expect the same ballpark as Path A
(~a few days, ~$100–150). To go faster/cheaper you can reduce `epochs_1st/2nd` (our data is
5× the German recipe's 51 h, so fewer epochs likely suffice) — watch the val Mel loss and
stop when it plateaus.
```
