"""
Inference Orpheus checkpoint-9000 from orphius-finetuning-abida-all volume
Following Training-TTS/orpheus inference pattern
"""

import modal
from pathlib import Path

app = modal.App("inference-orpheus-30000")

# Volume with checkpoints
checkpoint_volume = modal.Volume.from_name("orphius-finetuning-abida-all")

# Image
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "build-essential")
    .pip_install(
        "torch==2.6.0",
        "torchaudio==2.6.0",
        "unsloth",
        "snac",
        "transformers",
        "accelerate",
        "peft",
        "bitsandbytes",
        "soundfile",
        "sentencepiece",
        "protobuf",
        "numpy",
    )
)

# 10 unique Bangla sentences with different emotions
TEST_TEXTS = [
    # 1. Happy/Joyful
    "আজকে আমার জীবনের সবচেয়ে সুন্দর দিন! আমি এত খুশি যে কথায় প্রকাশ করতে পারছি না!",
    # 2. Sad/Melancholic
    "সব শেষ হয়ে গেছে, আর কিছুই বাকি নেই। মনটা ভীষণ খারাপ লাগছে।",
    # 3. Angry/Frustrated
    "এটা একদম অসহনীয়! তোমরা প্রতিবার একই ভুল করো, আমি আর সহ্য করতে পারছি না!",
    # 4. Excited/Enthusiastic
    "বিশ্বাস করতে পারছি না! আমার স্বপ্ন সত্যি হতে চলেছে! কত দিন এই মুহূর্তের জন্য অপেক্ষা করেছি!",
    # 5. Calm/Peaceful
    "শান্ত থাকুন, সবকিছু ঠিক হয়ে যাবে। ধৈর্য ধরে এগিয়ে যান, সময়ই সব সমাধান করবে।",
    # 6. Worried/Anxious
    "আমি খুব চিন্তিত, কি হবে জানি না। সবকিছু যদি ঠিক না হয় তাহলে কি করব?",
    # 7. Surprised/Amazed
    "এ কি! এটা তো অবিশ্বাস্য! এত সুন্দর জিনিস আমি জীবনে দেখিনি!",
    # 8. Grateful/Thankful
    "আপনার সাহায্যের জন্য আমি কৃতজ্ঞতায় মাথা নত করছি। আপনি না থাকলে আজ এই সফলতা সম্ভব হতো না।",
    # 9. Disappointed/Regretful
    "হায়, যদি সেদিন সেই সিদ্ধান্ত না নিতাম। এখন শুধু আফসোস আর আফসোস।",
    # 10. Hopeful/Optimistic
    "আগামীকাল নতুন একটি দিন, নতুন সম্ভাবনা। আমি বিশ্বাস করি সবকিছু ভালো হবে।",
]


@app.function(
    image=image,
    gpu="T4",
    volumes={
        "/checkpoint_data": checkpoint_volume,
    },
    timeout=3600,
    memory=32768,
)
def run_inference():
    """Inference Orpheus checkpoint-9000 with Bangla sentences"""
    import torch
    import soundfile as sf
    from pathlib import Path

    checkpoint_volume.reload()

    print("=" * 70, flush=True)
    print("ORPHEUS INFERENCE: checkpoint-30000", flush=True)
    print("Volume: orphius-finetuning-abida-all", flush=True)
    print("=" * 70, flush=True)

    # List checkpoint contents
    ckpt_dir = Path("/checkpoint_data/checkpoints_combined/checkpoint-30000")
    if ckpt_dir.exists():
        print(f"\nCheckpoint contents:", flush=True)
        for f in sorted(ckpt_dir.iterdir()):
            size = f.stat().st_size / (1024 * 1024) if f.is_file() else 0
            print(f"  {f.name} ({size:.2f} MB)", flush=True)
    else:
        print(f"Checkpoint dir not found: {ckpt_dir}", flush=True)
        # List what's available
        base = Path("/checkpoint_data")
        print("\nVolume contents:", flush=True)
        for f in sorted(base.rglob("*"))[:50]:
            print(f"  {f}", flush=True)
        return []

    # ── Load base model + LoRA adapter from checkpoint ──
    print("\n[1/4] Loading Orpheus model with LoRA adapter...", flush=True)
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="canopylabs/orpheus-3b-0.1-pretrained",
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )

    # Apply LoRA with same config as training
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

    # Load the LoRA weights from checkpoint
    from peft import PeftModel
    print(f"  Loading adapter weights from {ckpt_dir}...", flush=True)
    model.load_adapter(str(ckpt_dir), adapter_name="default")
    print("  Model loaded with checkpoint-30000 weights.", flush=True)

    # Switch to inference mode
    FastLanguageModel.for_inference(model)

    # ── Load SNAC model ──
    print("\n[2/4] Loading SNAC model...", flush=True)
    from snac import SNAC
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to("cuda")
    print("  SNAC model loaded.", flush=True)

    # ── Special tokens ──
    start_of_human = 128259   # tokeniser_length + 3 = 128256 + 3
    end_of_human = 128260     # tokeniser_length + 4
    start_of_ai = 128261      # tokeniser_length + 5
    end_of_ai = 128262        # tokeniser_length + 6
    pad_token_id = 128263     # tokeniser_length + 7
    start_of_speech = 128257  # tokeniser_length + 1
    end_of_speech = 128258    # tokeniser_length + 2
    end_of_text = 128009

    # ── Generate audio ──
    print("\n[3/4] Generating audio with different emotions...", flush=True)

    output_dir = Path("/checkpoint_data/inference_outputs_30000_emotions")
    output_dir.mkdir(exist_ok=True)

    # Labels for each emotion
    style_labels = [
        "happy_joyful", "sad_melancholic", "angry_frustrated", "excited_enthusiastic",
        "calm_peaceful", "worried_anxious", "surprised_amazed", "grateful_thankful",
        "disappointed_regretful", "hopeful_optimistic",
    ]

    results = []
    for i, text in enumerate(TEST_TEXTS, 1):
        try:
            label = style_labels[i-1] if i <= len(style_labels) else f"sent_{i}"
            print(f"\n  [{i}/{len(TEST_TEXTS)}] ({label}): {text[:60]}...", flush=True)

            # Preprocess prompt (following inference.py pattern)
            input_ids = tokenizer(text, return_tensors="pt").input_ids
            start_token = torch.tensor([[start_of_human]], dtype=torch.int64)
            end_tokens = torch.tensor([[end_of_text, end_of_human]], dtype=torch.int64)
            modified_input_ids = torch.cat([start_token, input_ids, end_tokens], dim=1)

            attention_mask = torch.ones_like(modified_input_ids)
            input_ids_cuda = modified_input_ids.to("cuda")
            attention_mask_cuda = attention_mask.to("cuda")

            # Generate
            generated_ids = model.generate(
                input_ids=input_ids_cuda,
                attention_mask=attention_mask_cuda,
                max_new_tokens=1500,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                repetition_penalty=1.1,
                num_return_sequences=1,
                eos_token_id=end_of_speech,
                use_cache=True,
            )

            # Post-process: find start_of_speech token and extract audio codes
            token_to_find = start_of_speech
            token_to_remove = end_of_speech
            token_indices = (generated_ids == token_to_find).nonzero(as_tuple=True)

            if len(token_indices[1]) > 0:
                last_occurrence_idx = token_indices[1][-1].item()
                cropped_tensor = generated_ids[:, last_occurrence_idx + 1:]
            else:
                cropped_tensor = generated_ids

            # Remove end_of_speech tokens
            processed_rows = [row[row != token_to_remove] for row in cropped_tensor]

            for row in processed_rows:
                row_length = row.size(0)
                new_length = (row_length // 7) * 7
                trimmed_row = row[:new_length]
                code_list = [t.item() - 128266 for t in trimmed_row]

                if len(code_list) < 7:
                    print(f"    Warning: Too few audio codes ({len(code_list)}), skipping", flush=True)
                    continue

                # Redistribute codes to SNAC layers
                layer_1, layer_2, layer_3 = [], [], []
                for j in range((len(code_list) + 1) // 7):
                    layer_1.append(code_list[7 * j])
                    layer_2.append(code_list[7 * j + 1] - 4096)
                    layer_3.append(code_list[7 * j + 2] - (2 * 4096))
                    layer_3.append(code_list[7 * j + 3] - (3 * 4096))
                    layer_2.append(code_list[7 * j + 4] - (4 * 4096))
                    layer_3.append(code_list[7 * j + 5] - (5 * 4096))
                    layer_3.append(code_list[7 * j + 6] - (6 * 4096))

                codes = [
                    torch.tensor(layer_1).unsqueeze(0).to("cuda"),
                    torch.tensor(layer_2).unsqueeze(0).to("cuda"),
                    torch.tensor(layer_3).unsqueeze(0).to("cuda"),
                ]
                audio_hat = snac_model.decode(codes)

                # Save audio
                audio_np = audio_hat.detach().squeeze().cpu().numpy()
                output_filename = f"orpheus_30000_{label}.wav"
                output_path = output_dir / output_filename
                sf.write(str(output_path), audio_np, samplerate=24000)

                duration = len(audio_np) / 24000
                print(f"    Generated: {output_filename} ({duration:.2f}s)", flush=True)
                results.append(output_filename)

        except Exception as e:
            print(f"    Error generating text {i}: {e}", flush=True)
            import traceback
            traceback.print_exc()

    # Summary
    print(f"\n{'=' * 70}", flush=True)
    print("SUMMARY", flush=True)
    print(f"{'=' * 70}", flush=True)
    print(f"  Generated: {len(results)}/{len(TEST_TEXTS)} audio files", flush=True)
    print(f"  Output: {output_dir}", flush=True)

    for f in sorted(output_dir.glob("*.wav")):
        fsize = f.stat().st_size / 1024
        print(f"  {f.name} ({fsize:.1f} KB)", flush=True)

    checkpoint_volume.commit()

    print(f"\nDownload with:", flush=True)
    print(f"  modal volume get orphius-finetuning-abida-all inference_outputs_30000_emotions ./inference_outputs_30000_emotions", flush=True)
    print(f"{'=' * 70}", flush=True)

    return results


@app.local_entrypoint()
def main():
    print("Starting Orpheus inference with checkpoint-30000...", flush=True)
    results = run_inference.remote()
    print(f"\nInference complete! {len(results)} audio files generated.", flush=True)
