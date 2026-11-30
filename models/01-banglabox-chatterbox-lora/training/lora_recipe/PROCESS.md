# Fine-tuning Chatterbox TTS for Bangla — full process

Adapts **Resemble AI's Chatterbox Multilingual** (0.5B; Llama-based **T3** text→speech-token +
**S3Gen** flow-matching vocoder + **voice encoder**) to **Bangla** by extending its grapheme
tokenizer and LoRA-finetuning T3. Built on the **gokhaneraslan/chatterbox-finetuning** engine,
layered with our Bangla tokenizer-extension + **Brahmic warm-start** + verified config.

> **This is a fundamentally different paradigm from the Kokoro kit** (`kokoro_ft/`). See the
> comparison table below. In one line: **Kokoro = IPA phonemes, fixed 178 vocab; Chatterbox =
> raw graphemes, extensible vocab + built-in voice cloning + emotion control.**

---

## Verification status (why we're confident)

Everything below was checked against source + **empirically on your real 220k-row corpus**
(`tier_a_scripts_final.csv`), not assumed. Four independent subagents cross-verified the
mechanism; all converged.

| Claim | How verified | Result |
|---|---|---|
| **Which tokenizer the toolkit actually uses** | read toolkit `tts.py` — Standard mode loads **`EnTokenizer`**, which does **NO NFKD/lowercase** (just space→`[SPACE]`, raw encode) | tokenizer sees text **as-stored** |
| Corpus is stored **precomposed** | scanned raw bytes of 220k rows | `য়`=267k, `ো`=167k, `ড়`=36k, `ৌ`=6.9k, `ঢ়`=666 as SINGLE codepoints |
| Bengali graphemes tokenize cleanly | built extended tokenizer, ran the **exact EnTokenizer path** (raw, no NFKD) on real rows | **0 `[UNK]`** over 461,797 tokens |
| Full-corpus coverage (raw + NFKD union) | analyzed **every codepoint** in 220k rows | 75 Bangla tokens added, **0 uncovered** in either form |
| Warm-start targets exist | 124 Devanagari tokens in base vocab; precomposed `ো/ৌ`→`ो/ौ`, `য়/ড়/ঢ়`→`य/ड/ढ` | **74/75** warm-start; only `ৗ` mean-init |
| Only `text_emb`/`text_head` are vocab-sized; `text_tokens_dict_size` must match | read `resemble-ai/chatterbox` `t3.py`+`t3_config.py`; toolkit `train.py:60` | toolkit sets it from `new_vocab_size` ✓ |
| `punc_norm` is safe for Bangla | read its source | caseless no-op; only touches Latin punctuation; danda `।` untouched |
| Bengali is achievable | `reenigne314/chatterbox-indic-lora` did **exactly this recipe** | CER 0.245 @ **15h**; we have **~245h** |

> **⚠️ The critical catch (why this needed a second validation pass):** the toolkit's `EnTokenizer`
> does **not** NFKD-normalize (unlike upstream `MTLTokenizer`). Your corpus stores **precomposed**
> chars (`য়` 267k×, `ো` 167k×). A decomposed-only vocab would have `[UNK]`'d them hundreds of
> thousands of times. The extend script now collects the **union of raw + NFKD forms**, so it's
> correct under *either* tokenizer.

**Guarantee:** the tokenizer extension is *data-driven over both raw and NFKD forms* — it adds every
Bengali codepoint your text can present, so a Bengali char can **never** become `[UNK]` (verified: 0
over 461k real tokens). Warm-start vs mean-init only affects init *quality*: **74/75** chars
warm-start from Devanagari; the lone mean-init is `ৗ` (au-length-mark, no Devanagari equivalent).
For the tier_a corpus, `new_vocab_size = 2529`.

---

## Kokoro vs Chatterbox (both in this project)

| | **Kokoro** (`kokoro_ft/`) | **Chatterbox** (`chatterbox_ft/`) |
|---|---|---|
| Size / arch | 82M, StyleTTS2 + ISTFTNet | 0.5B, Llama T3 + S3Gen flow |
| Text unit | **IPA phonemes** (espeak-`bn`) | **raw graphemes** (no G2P!) |
| Vocab | fixed 178, normalize into it | **extend** with Bengali graphemes |
| New-lang method | finetune whole model | LoRA on T3 + warm-started new embeddings |
| Voice cloning | limited (single-speaker) | **built-in zero-shot** cloning |
| Extras | — | **emotion/exaggeration** control |
| Output SR | 24 kHz | 24 kHz (trains at 16 kHz internally) |
| Data need | more | ~15h works; more is better |
| G2P dependency | yes (espeak quality ceiling) | **none** (learns script directly) |

---

## Files in this folder

```
chatterbox_ft/
├── PROCESS.md                        ← this file
├── setup_pod.sh                      ← one-shot bootstrap (clone engine, extend tokenizer, patch, prep)
├── config_bangla.py                  ← drop-in src/config.py (is_turbo=False, LoRA r32, all best-practices)
└── scripts/
    ├── make_ljspeech_bangla.py       ← your pairs → LJSpeech (ID|RawText|NormText) + 24k mono wavs
    ├── extend_tokenizer_bangla.py    ← add Bengali graphemes (NFKD-safe) + build Brahmic warm-start map
    ├── bangla_warmstart.py           ← copy Devanagari embeddings into new Bengali rows (the quality lever)
    └── (engine provides train.py, inference.py, merge_lora.py, src/*)
```

---

## Step-by-step

### 0. Provision
A CUDA GPU (10 GB+; A100 comfortable). Copy this folder to the pod.

```bash
scp -r chatterbox_ft root@<pod-ip>:/workspace/
```

### 1. Bootstrap
```bash
cd /workspace/chatterbox_ft
export BANGLA_METADATA=/workspace/tier_a_scripts_final.csv   # your CSV (has normalized_text col)
export BANGLA_AUDIO_ROOT=/workspace/<wav-root>
bash setup_pod.sh
```
This clones the engine, installs deps, copies our config/scripts in, downloads Chatterbox base
models + tokenizer, builds the LJSpeech dataset, **extends the tokenizer with Bangla + writes the
warm-start map**, injects `new_vocab_size`, and **patches `train.py` to apply the warm-start**.

### 2. Set an UNSEEN reference clip (important)
Put a held-out Bangla speaker clip at `chatterbox-finetuning/speaker_reference/heldout_bangla.wav`.
The training inference-callback uses it to synthesize monitoring samples. **Never** use a training
clip as the reference — it makes samples look better than they are.

### 3. Train
```bash
cd /workspace/chatterbox-finetuning
python train.py
```
- **Judge by EAR, not loss.** Text+speech loss sits ~flat (~3.2) regardless of quality. Listen to
  the callback WAVs in `chatterbox_output/` each checkpoint (every 500 steps).
- **Stop early.** LLM-TTS overfits into silent/`<EOS>`-collapse if trained too long. Grab the best
  checkpoint *before* that. With ~245h + LoRA, quality should arrive within a few epochs.

### 4. Pack + test
```bash
python merge_lora.py          # bake LoRA into a standalone model
python inference.py           # set language_id=None (Bangla isn't a registered lang), cfg_weight=0
```

---

## Failure modes to watch (all from confirmed community reports)

| Symptom | Cause | Mitigation (already applied / to apply) |
|---|---|---|
| Gibberish on Bangla | using **Turbo** (GPT-2 BPE shatters non-Latin) | ✅ `is_turbo=False` (Standard grapheme) |
| Model re-reads reference, ignores text ("autoencoder collapse") | weak/mean-init new embeddings | ✅ **Brahmic warm-start** (the key fix) + frozen base via LoRA |
| Silent audio after N steps | overfit → immediate `<EOS>` | save every 500 steps, **stop early by ear** |
| `[UNK]` / script not learned | graphemes not added, or NFKD mismatch | ✅ data-driven NFKD extension (verified 0 `[UNK]`) |
| Catastrophic forgetting | full-FT overwrites base | ✅ LoRA (freezes base weights) |
| Hindi/foreign accent | reference mismatch / thin data | match reference to Bangla; `cfg_weight=0`; 245h helps |
| Dimension mismatch on load | `new_vocab_size` ≠ tokenizer size | ✅ setup injects exact `NEW_VOCAB_SIZE.txt` |

Frozen throughout (verified language-independent): **S3Gen vocoder + voice/speaker encoder**.
Only **T3** (text→speech-token) learns Bangla.

---

## Realistic expectation

The only public Bengali Chatterbox got **CER ~0.245 from 15h + 2 speakers** — *intelligible with a
slight non-native accent*, not native-perfect (CER only; no naturalness eval). We bring **~245h**,
so intelligibility should be as good or better, though accent/naturalness depend on speaker
diversity and data quality. Chatterbox's advantage over the Kokoro path: **built-in voice cloning
and emotion control**, and **no espeak-G2P dependency** (it learns the script directly).

## Tuning notes (from cross-checking real new-language finetunes)
- **LoRA sized for 245h.** The proven Bengali recipe used r=32 — but on ~15h. For our ~245h (25×
  the toolkit's LoRA threshold) we set **r=64 / α=128 + MLP modules** (`gate/up/down` added to
  `q/k/v/o`), the consensus target set for a NEW language. For **maximum** Bangla quality, consider a
  **Full-FT** instead (`is_lora=False` → LR 1e-5, ~1–2 epochs) as others did for >600h — more
  capacity, higher overfit/forgetting risk. Judge by the callback either way.
- **Few epochs, early stop.** 220k clips is large; `num_epochs=3` (LoRA) is a ceiling — expect ~2–4
  and stop when a held-out Whisper CER / the callback samples plateau (loss is ~flat and misleading).
- **Gradient clipping** is on (HF Trainer default `max_grad_norm=1.0`) — the guard against the
  "loss in the billions" blow-up others hit with fresh embedding rows.
- **Pure-Bangla vs code-switching.** Your `normalized_text` is pure Bangla (no Latin), so fully
  training the embedding (`modules_to_save`) is safe. If you later add Bangla+English data, call
  `install_embedding_grad_mask(model, 2454)` (in `bangla_warmstart.py`) to freeze the base rows and
  protect English — the documented "no catastrophic forgetting" method.
- **Inference:** feed text in the same (precomposed) form as training; use `language_id=None`
  (Bangla isn't a registered lang) and `cfg_weight=0`. **Denoise the reference clip** (highpass ~70,
  `afftdn`, lowpass ~11k) — reference noise bakes into every generation.
- **Batch 16 / grad_accum 2** on A100 80GB; drop batch + raise grad_accum if OOM (grad checkpointing on).
- **Digits:** trained on `normalized_text` (clean; digits handled upstream). `--normalize-digits`
  expands ০–৯ to words if you ever train on raw text.

## 🛑 Don't-waste-GPU pre-flight checklist (from auditing real finetunes)

Every item below is a documented way people burned a full run. `setup_pod.sh` now enforces the
starred (★) ones automatically; the rest are your call at train/infer time.

**Before the first step:**
- ★ **Standard model, `is_turbo=False`.** Turbo (GPT-2 BPE) shatters non-Latin → gibberish; every Turbo new-language attempt failed.
- ★ **`new_vocab_size == len(tokenizer.json vocab)`** exactly (setup asserts it). Mismatch → `size mismatch` crash or ~1e12 loss.
- ★ **Warm-start applied** (setup hard-fails if the train.py anchor is missing). Mean-init alone → posterior/autoencoder collapse.
- ★ **`is_multilingual` patched to `>= 2454`** so extending the vocab doesn't disable the inference AlignmentStreamAnalyzer (your callback samples need it).
- ★ **min-dur ≥ 3.5s** (> `prompt_duration` 3.0) so the conditioning prompt is never zero-padded silence; **max-dur 12s** ≪ 34s so the stop token is never truncated; **text ≤ ~220 chars** so text isn't truncated out of alignment with audio.
- ★ **torch runs on the GPU** (setup guards the `torch==2.6` pin that bricks Blackwell/RTX-50xx → installs cu128).
- **IDs are unique + non-numeric** (setup prefixes `u_`); a stray `|` in text is stripped (would crash the pipe-parser).
- **Reference/training clips denoised** (`highpass=70,afftdn,lowpass=11000`) — noise bakes permanently into the cloned voice (`make_ljspeech --denoise`).

**Then a 5-step DRY RUN before committing hours:**
- Step-1 loss **≥ 1e3** → index/vocab bug, **abort in minutes**.
- Loss **stuck ~3.0–3.2 and won't drop** → posterior collapse (model isn't learning text), **abort** — this is a *failure* signal here, not "normal flat loss."
- Healthy = clear initial drop, then gradual decline.

**During training — judge by EAR, not loss:**
- Use the inference-callback WAVs; **keep the EARLIEST checkpoint that sounds right** (over-training collapses to silent `<EOS>` or babble; the Finnish finetune shipped step 986, not the final).
- **Collapse probe:** synthesize with a **held-out reference** + text **not** in training. If the output copies the reference / ignores the text → posterior collapse (raise conditioning dropout above the toolkit's 20%, add data, or use a *different-utterance* prompt).
- LoRA r=64/α=128 + MLP for ~245h (raised from the 15h-recipe's r=32); full-FT (`is_lora=False`, LR 1e-5) is the max-quality alternative. Expect ~2–4 epochs to suffice, not 10.

**At inference (Bangla):**
- **Prepend `[bn]`** to text (same tag trained on) · **`language_id=None`** (Bangla isn't a registered lang) · **`cfg_weight=0.0`** (cross-lingual; else the reference accent bleeds in).
- **`max_new_tokens=4096`**, temp **0.6**, top_p **0.92**, repetition_penalty **1.25**; chunk long text to sentences.
- **Re-instantiate the model per clip** in batch eval (AlignmentStreamAnalyzer forward-hook leak, PR #510 — clips 2–5 return garbage otherwise); reuse `prepare_conditionals()` within a single reference.
- **Verify you're loading YOUR checkpoint**, not the pip `chatterbox` package (a documented "finetune did nothing" trap).
- Don't re-run `setup.py` after extending — it re-downloads the base tokenizer and breaks train↔inference vocab consistency.
- ★ **Infer through the TOOLKIT's own path (`inference.py`/`EnTokenizer`), the SAME tokenizer training used** — do NOT load the trained weights into *upstream* `ChatterboxMultilingualTTS`. Upstream's `MTLTokenizer` applies NFKD (decomposes Bengali matras `ো`→`ে`+`া`) while the toolkit's `EnTokenizer` does not; mixing them means the model is queried on token ids it never trained → garbled output. (Our extend adds both raw+NFKD forms so neither path `[UNK]`s, but the *operative* rule is: one tokenizer, both ends.) Upstream would also reject `bn` at `mtl_tts.py` `SUPPORTED_LANGUAGES` — if you ever must use it, add `"bn"` there AND keep the NFKD-decomposed vocab. Verified against upstream `resemble-ai/chatterbox` (master): `text_emb`/`text_head` size from `text_tokens_dict_size`; `[bn]` lowercase-bracketed is the trained tag format; Bengali absent from v2/v3, vocab 2454 stable.

## Sources
- Engine: [gokhaneraslan/chatterbox-finetuning](https://github.com/gokhaneraslan/chatterbox-finetuning)
- Base model + tokenizer: [resemble-ai/chatterbox](https://github.com/resemble-ai/chatterbox) · [ResembleAI/chatterbox (HF)](https://huggingface.co/ResembleAI/chatterbox)
- Bengali prior art: [reenigne314/chatterbox-indic-lora](https://huggingface.co/reenigne314/chatterbox-indic-lora)
- Requests/pitfalls: chatterbox issues [#247](https://github.com/resemble-ai/chatterbox/issues/247) (Bengali), [#139](https://github.com/resemble-ai/chatterbox/issues/139) (finetune scripts), [#373](https://github.com/resemble-ai/chatterbox/issues/373) (normalization), gokhaneraslan issues #6/#7/#12/#15/#16.
