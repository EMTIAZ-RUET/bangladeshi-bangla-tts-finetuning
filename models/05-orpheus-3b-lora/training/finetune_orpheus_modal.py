"""
Orpheus TTS Fine-tuning with COMBINED dataset on Modal
  - adiba-all-data (39K samples)
  - xtts-finetune-data/dataset (60K samples - LIMITED)
Total: ~99K samples
100 epochs, output volume: orphius-finetuning-abida-all
OPTIMIZED: Batched SNAC + Multi-GPU parallel processing
"""

import modal
from pathlib import Path

app = modal.App("orpheus-finetune-combined-fast")

# Volumes
dataset_volume_1 = modal.Volume.from_name("adiba-all-data")
dataset_volume_2 = modal.Volume.from_name("xtts-finetune-data")
output_volume = modal.Volume.from_name("orphius-finetuning-abida-all", create_if_missing=True)

# Image
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "build-essential")
    .pip_install(
        "torch==2.6.0",
        "torchaudio==2.6.0",
        "unsloth",
        "snac",
        "datasets",
        "transformers",
        "accelerate",
        "peft",
        "bitsandbytes",
        "soundfile",
        "python-dotenv",
        "sentencepiece",
        "protobuf",
        "trl",
        "scipy",
        "numpy",
    )
)


@app.function(
    image=image,
    gpu="H100",  # Single GPU - Unsloth does NOT support multi-GPU training
    volumes={
        "/dataset_src_1": dataset_volume_1,
        "/dataset_src_2": dataset_volume_2,
        "/output": output_volume,
    },
    timeout=86400,
    memory=65536,
)
def finetune_orpheus():
    """Fine-tune Orpheus with batched SNAC + multi-GPU processing"""
    import os
    import json
    import time
    import torch
    import torchaudio
    import torchaudio.transforms as T
    import numpy as np
    import locale
    from datasets import Dataset
    from pathlib import Path
    from concurrent.futures import ThreadPoolExecutor

    locale.getpreferredencoding = lambda: "UTF-8"

    dataset_volume_1.reload()
    dataset_volume_2.reload()
    output_volume.reload()

    print("=" * 80, flush=True)
    print("ORPHEUS FINE-TUNING: COMBINED DATASET (100 epochs)", flush=True)
    print("SINGLE GPU: Unsloth requires single GPU for training", flush=True)
    print("=" * 80, flush=True)

    # ── Explore dataset 2 ──
    print("\n[0/5] Exploring xtts-finetune-data/dataset structure...", flush=True)
    ds2_base = Path("/dataset_src_2/dataset")
    if ds2_base.exists():
        print(f"  Found /dataset_src_2/dataset/", flush=True)
        for f in sorted(ds2_base.iterdir())[:10]:
            if f.is_file():
                print(f"    {f.name} ({f.stat().st_size / 1024:.1f} KB)", flush=True)
            else:
                count = sum(1 for _ in f.iterdir()) if f.is_dir() else 0
                print(f"    {f.name}/ ({count} items)", flush=True)

    # ── Constants ──
    tokeniser_length = 128256
    start_of_text = 128000
    end_of_text = 128009
    start_of_speech = tokeniser_length + 1
    end_of_speech = tokeniser_length + 2
    start_of_human = tokeniser_length + 3
    end_of_human = tokeniser_length + 4
    start_of_ai = tokeniser_length + 5
    end_of_ai = tokeniser_length + 6
    pad_token = tokeniser_length + 7

    # ── Step 1: Load model ──
    print("\n[1/5] Loading Orpheus model...", flush=True)
    from unsloth import FastLanguageModel, is_bfloat16_supported

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="canopylabs/orpheus-3b-0.1-pretrained",
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=64,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=False,
        loftq_config=None,
    )
    print("  Model loaded with LoRA adapters.", flush=True)

    # ── Step 2: Load SNAC model (only if cache doesn't exist) ──
    cache_path = Path("/output/tokenized_combined_dataset_99k")
    need_snac = not (cache_path.exists() and (cache_path / "dataset_info.json").exists())
    snac_model_0 = None
    if need_snac:
        print("\n[2/5] Loading SNAC model on GPU...", flush=True)
        from snac import SNAC
        snac_model_0 = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to("cuda:0")
        print("  SNAC model loaded on GPU 0.", flush=True)
    else:
        print("\n[2/5] SNAC not needed (cached dataset found).", flush=True)

    # ── Step 3: Load dataset ──
    print("\n[3/5] Loading combined dataset...", flush=True)

    texts = []
    audio_paths = []

    def load_ljspeech_metadata(metadata_path, wavs_dir, label="", max_samples=None):
        count = 0
        if not metadata_path.exists():
            return count
        with open(metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("audio_file"):
                    continue
                parts = line.split("|")
                if len(parts) >= 2:
                    wav_path = wavs_dir / parts[0]
                    if wav_path.exists():
                        audio_paths.append(str(wav_path))
                        texts.append(parts[1])
                        count += 1
                        if max_samples and count >= max_samples:
                            break
        return count

    count1 = load_ljspeech_metadata(
        Path("/dataset_src_1/metadata.csv"),
        Path("/dataset_src_1/wavs"),
        label="adiba-all-data"
    )
    print(f"  adiba-all-data: {count1} samples", flush=True)

    # Dataset 2 - LIMITED TO 60K SAMPLES
    ds2_count = 0
    MAX_DS2_SAMPLES = 60000
    ds2_paths = [
        (Path("/dataset_src_2/dataset/metadata.csv"), Path("/dataset_src_2/dataset/wavs")),
        (Path("/dataset_src_2/dataset/metadata_train.csv"), Path("/dataset_src_2/dataset/wavs")),
    ]
    for meta_path, wavs_path in ds2_paths:
        if meta_path.exists():
            ds2_count = load_ljspeech_metadata(meta_path, wavs_path, label="xtts-finetune-data", max_samples=MAX_DS2_SAMPLES)
            print(f"  xtts-finetune-data ({meta_path.name}): {ds2_count} samples (limited to {MAX_DS2_SAMPLES})", flush=True)
            break
    if ds2_count == 0:
        print("  Scanning for csv files...", flush=True)
        for csv_file in Path("/dataset_src_2").rglob("*.csv"):
            parent = csv_file.parent
            wavs_candidate = parent / "wavs"
            if wavs_candidate.exists():
                ds2_count = load_ljspeech_metadata(csv_file, wavs_candidate, label=str(csv_file), max_samples=MAX_DS2_SAMPLES)
                if ds2_count > 0:
                    print(f"  Found: {csv_file.name} with {ds2_count} samples (limited to {MAX_DS2_SAMPLES})", flush=True)
                    break

    total = len(texts)
    print(f"\n  TOTAL COMBINED: {total} samples", flush=True)

    # ── Step 4: SNAC tokenization (single GPU) or load cache ──
    if cache_path.exists() and (cache_path / "dataset_info.json").exists():
        print("\n[4/5] Loading CACHED tokenized dataset...", flush=True)
        dataset = Dataset.load_from_disk(str(cache_path))
        print(f"  Loaded {len(dataset)} samples from cache.", flush=True)
        if snac_model_0 is not None:
            del snac_model_0
        torch.cuda.empty_cache()
    else:
        print(f"\n[4/5] SNAC tokenization ({total} samples, single GPU)...", flush=True)
        print("  Strategy: 16 samples/batch, 1 GPU", flush=True)

        BATCH_SIZE = 16
        MAX_AUDIO_LEN = 480000  # 20 seconds at 24kHz

        def load_and_resample_batch(paths):
            """Load batch of audio files and resample to 24kHz"""
            waveforms = []
            for path in paths:
                try:
                    waveform, sr = torchaudio.load(path)
                    if waveform.shape[0] > 1:
                        waveform = waveform.mean(dim=0, keepdim=True)
                    waveform = waveform.squeeze(0).to(dtype=torch.float32)
                    if sr != 24000:
                        waveform = T.Resample(orig_freq=sr, new_freq=24000)(waveform)
                    # Truncate if too long
                    if len(waveform) > MAX_AUDIO_LEN:
                        waveform = waveform[:MAX_AUDIO_LEN]
                    waveforms.append(waveform)
                except:
                    waveforms.append(None)
            return waveforms

        def encode_batch_snac(waveforms, snac_model, device):
            """Encode batch of waveforms with SNAC"""
            valid_waveforms = [w for w in waveforms if w is not None]
            if not valid_waveforms:
                return [None] * len(waveforms)

            # Pad to same length
            max_len = max(len(w) for w in valid_waveforms)
            padded = []
            for w in valid_waveforms:
                if len(w) < max_len:
                    w = torch.nn.functional.pad(w, (0, max_len - len(w)))
                padded.append(w.unsqueeze(0).unsqueeze(0))  # [1, 1, samples]

            # Stack into batch
            batch = torch.cat(padded, dim=0).to(device)  # [batch, 1, samples]

            # SNAC encode batch
            with torch.inference_mode():
                codes = snac_model.encode(batch)

            # Extract codes for each sample
            all_results = []
            for b in range(len(valid_waveforms)):
                sample_codes = []
                for i in range(codes[0].shape[1]):
                    sample_codes.extend([
                        codes[0][b][i].item() + 128266,
                        codes[1][b][2*i].item() + 128266 + 4096,
                        codes[2][b][4*i].item() + 128266 + (2*4096),
                        codes[2][b][(4*i)+1].item() + 128266 + (3*4096),
                        codes[1][b][(2*i)+1].item() + 128266 + (4*4096),
                        codes[2][b][(4*i)+2].item() + 128266 + (5*4096),
                        codes[2][b][(4*i)+3].item() + 128266 + (6*4096),
                    ])
                all_results.append(sample_codes)

            # Map back to original order
            result_idx = 0
            final_results = []
            for w in waveforms:
                if w is not None:
                    final_results.append(all_results[result_idx])
                    result_idx += 1
                else:
                    final_results.append(None)
            return final_results

        def remove_dup_frames(codes):
            if codes is None or len(codes) % 7 != 0:
                return codes
            result = codes[:7]
            for i in range(7, len(codes), 7):
                if codes[i] != result[-7]:
                    result.extend(codes[i:i+7])
            return result

        # Process in batches on single GPU
        all_results = []
        start_time = time.time()

        print("  Starting SNAC tokenization on GPU 0...", flush=True)
        for i in range(0, total, BATCH_SIZE):
            batch_paths = audio_paths[i:i+BATCH_SIZE]
            batch_texts = texts[i:i+BATCH_SIZE]

            # Load batch
            waveforms = load_and_resample_batch(batch_paths)

            # Encode batch
            codes_batch = encode_batch_snac(waveforms, snac_model_0, "cuda:0")

            # Process results
            for codes, text in zip(codes_batch, batch_texts):
                if codes is not None:
                    codes = remove_dup_frames(codes)
                    if len(codes) >= 7:
                        all_results.append((codes, text))

            # Progress
            if (i + BATCH_SIZE) % 1000 == 0:
                total_processed = len(all_results)
                elapsed = time.time() - start_time
                rate = total_processed / elapsed if elapsed > 0 else 0
                eta = (total - total_processed) / rate if rate > 0 else 0
                print(f"  [{total_processed}/{total}] "
                      f"{rate:.1f} samples/s, ETA: {eta/3600:.1f}h", flush=True)

        all_codes_list = [r[0] for r in all_results]
        valid_texts = [r[1] for r in all_results]

        elapsed = time.time() - start_time
        final_rate = len(all_codes_list) / elapsed
        print(f"\n  SNAC tokenization done in {elapsed/3600:.1f}h", flush=True)
        print(f"  Valid: {len(all_codes_list)}, Failed: {total - len(all_codes_list)}", flush=True)
        print(f"  Average speed: {final_rate:.1f} samples/s", flush=True)

        # Free SNAC model
        del snac_model_0
        torch.cuda.empty_cache()

        # Build input_ids
        print("  Building input_ids...", flush=True)
        all_input_ids = []
        all_labels = []
        all_attention = []

        for i in range(len(valid_texts)):
            text_ids = tokenizer.encode(valid_texts[i], add_special_tokens=True)
            text_ids.append(end_of_text)
            input_ids = (
                [start_of_human] + text_ids + [end_of_human]
                + [start_of_ai] + [start_of_speech]
                + all_codes_list[i]
                + [end_of_speech] + [end_of_ai]
            )
            all_input_ids.append(input_ids)
            all_labels.append(input_ids)
            all_attention.append([1] * len(input_ids))

        del all_codes_list

        # Create dataset
        dataset = Dataset.from_dict({
            "input_ids": all_input_ids,
            "labels": all_labels,
            "attention_mask": all_attention,
        })

        # Save cache
        print("  Saving tokenized dataset to cache...", flush=True)
        dataset.save_to_disk(str(cache_path))
        output_volume.commit()
        print("  Cache saved!", flush=True)

    print(f"  Final dataset: {len(dataset)} samples", flush=True)

    # Filter out samples exceeding model max context length (2048)
    MAX_SEQ_LEN = 2048
    print(f"  Filtering samples > {MAX_SEQ_LEN} tokens (model max context)...", flush=True)
    before_count = len(dataset)
    dataset = dataset.filter(lambda x: len(x["input_ids"]) <= MAX_SEQ_LEN)
    after_count = len(dataset)
    removed = before_count - after_count
    print(f"  Removed {removed} samples ({removed*100/before_count:.1f}%) exceeding {MAX_SEQ_LEN} tokens", flush=True)
    print(f"  Remaining: {after_count} clean samples", flush=True)

    # ── Step 5: Train ──
    print("\n[5/5] Starting training (100 epochs, 1x H100, batch=12, grad_accum=4)...", flush=True)
    from transformers import TrainingArguments, Trainer

    output_dir = "/output/checkpoints_combined"

    training_args = TrainingArguments(
        per_device_train_batch_size=12,
        gradient_accumulation_steps=4,  # Doubled from 2 to compensate for single GPU (effective batch=48)
        save_strategy="steps",
        save_steps=1000,
        warmup_steps=50,
        num_train_epochs=100,
        learning_rate=2e-4,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=10,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=3407,
        output_dir=output_dir,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
    )

    # Per-batch padding collator matching official Orpheus approach:
    # Labels padded with pad_token (not -100) to avoid Unsloth fused CE crash
    import torch as _torch
    _pad_token = pad_token  # 128263

    def padding_collator(features):
        max_len = max(len(f["input_ids"]) for f in features)
        max_len = ((max_len + 7) // 8) * 8  # Round up to multiple of 8
        batch = {}
        for key in ["input_ids", "labels", "attention_mask"]:
            padded = []
            for f in features:
                seq = list(f[key])
                if key == "attention_mask":
                    pad_val = 0
                else:
                    pad_val = _pad_token  # Use pad_token for both input_ids and labels
                seq = seq + [pad_val] * (max_len - len(seq))
                padded.append(seq)
            batch[key] = _torch.tensor(padded, dtype=_torch.long)
        return batch

    trainer = Trainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        data_collator=padding_collator,
    )

    print("  Training started!", flush=True)
    trainer_stats = trainer.train()
    print(f"  Training complete! Runtime: {trainer_stats.metrics['train_runtime']:.0f}s", flush=True)

    # Save
    print("\nSaving LoRA adapters...", flush=True)
    lora_dir = "/output/Orpheus-combined-lora"
    model.save_pretrained(lora_dir)
    tokenizer.save_pretrained(lora_dir)

    print("\nMerging model to 16bit...", flush=True)
    merged_dir = "/output/Orpheus-combined-merged"
    try:
        model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")
        print(f"  Merged model saved!", flush=True)
    except Exception as e:
        print(f"  Merge failed: {e}", flush=True)

    output_volume.commit()

    print("\n" + "=" * 80, flush=True)
    print("ORPHEUS FINE-TUNING COMPLETE!", flush=True)
    print("=" * 80, flush=True)

    return "Done!"


@app.local_entrypoint()
def main():
    print("=" * 80)
    print("ORPHEUS FINE-TUNING: COMBINED DATASET (100 epochs)")
    print("SINGLE GPU: Unsloth requires single GPU for training")
    print("=" * 80)
    finetune_orpheus.spawn()
    print("\nTraining spawned in DETACHED mode!")
    print("Monitor: https://modal.com/apps")
