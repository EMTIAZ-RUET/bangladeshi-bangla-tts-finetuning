#!/usr/bin/env python3
"""
Complete Bangla Chatterbox TTS Training using gokhaneraslan/chatterbox-finetuning
Based on: https://github.com/gokhaneraslan/chatterbox-finetuning
"""

import modal

app = modal.App("bangla-chatterbox-complete")

# Volumes
audio_volume = modal.Volume.from_name("tts-audio-data", create_if_missing=False)
model_volume = modal.Volume.from_name("bangla-chatterbox-models", create_if_missing=True)

# Paths
DATA_PATH = "/data"
MODEL_PATH = "/models"

# Bengali vocab size from our tokenizer
BANGLA_VOCAB_SIZE = 240

# Image with all dependencies
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg")
    .pip_install(
        "torch==2.3.1",
        "torchaudio==2.3.1",
        "transformers==4.44.2",
        "safetensors==0.4.5",
        "numpy",
        "librosa",
        "soundfile",
        "tqdm",
        "huggingface_hub",
        "accelerate",
        "datasets",
    )
    .run_commands(
        "cd /tmp && git clone https://github.com/gokhaneraslan/chatterbox-finetuning.git",
    )
)


@app.function(
    image=image,
    timeout=3600,
    volumes={DATA_PATH: audio_volume, MODEL_PATH: model_volume},
)
def prepare_dataset_ljspeech_format():
    """Convert our Bengali dataset to LJSpeech format"""
    from pathlib import Path
    import shutil

    print("=" * 70)
    print("  Preparing Dataset in LJSpeech Format")
    print("=" * 70)

    # Source data
    audio_dir = Path(DATA_PATH) / "audio_output"
    csv_file = Path(DATA_PATH) / "audio_mapping_merged.csv"

    # Target directory (LJSpeech format)
    target_dir = Path("/tmp/MyTTSDataset")
    target_wavs = target_dir / "wavs"
    target_wavs.mkdir(parents=True, exist_ok=True)

    print(f"\n✓ Source audio: {audio_dir}")
    print(f"✓ Source CSV: {csv_file}")
    print(f"✓ Target: {target_dir}")

    # Create metadata.csv in LJSpeech format
    # Format: ID|RawText|NormText
    metadata_path = target_dir / "metadata.csv"

    valid_count = 0
    with open(csv_file, 'r', encoding='utf-8') as f_in:
        with open(metadata_path, 'w', encoding='utf-8') as f_out:
            for line in f_in:
                parts = line.strip().split('|')
                if len(parts) == 2:
                    audio_filename, text = parts
                    source_audio = audio_dir / audio_filename

                    if source_audio.exists():
                        # Copy audio to wavs/
                        target_audio = target_wavs / audio_filename
                        if not target_audio.exists():
                            shutil.copy(source_audio, target_audio)

                        # Write metadata: ID|RawText|NormText
                        file_id = audio_filename.replace('.wav', '')
                        f_out.write(f"{file_id}|{text}|{text}\n")
                        valid_count += 1

    print(f"\n✓ Created {valid_count:,} entries")
    print(f"✓ Metadata: {metadata_path}")
    print(f"✓ Audio files: {target_wavs}")

    # Copy Bengali tokenizer
    bangla_tokenizer_src = Path("/data/bangla_tokenizer") / "tokenizer.json"
    if not bangla_tokenizer_src.exists():
        # Need to upload it
        print("\n⚠️  Bengali tokenizer not found in volume!")
        print("Upload bangla_tokenizer/tokenizer.json to volume first")
        return None, valid_count

    return str(target_dir), valid_count


@app.function(
    image=image,
    gpu="H100",
    timeout=86400,  # 24 hours
    volumes={DATA_PATH: audio_volume, MODEL_PATH: model_volume},
    cpu=8,
    memory=40960,
)
def train_bangla_chatterbox(dataset_path: str):
    """Train Chatterbox with Bengali tokenizer"""
    import sys
    import os
    import shutil
    from pathlib import Path

    sys.path.insert(0, "/tmp/chatterbox-finetuning")
    sys.path.insert(0, "/tmp/chatterbox-finetuning/src")

    print("=" * 70)
    print("  Training Bangla Chatterbox TTS")
    print("=" * 70)

    # Setup working directory
    work_dir = Path("/tmp/chatterbox-work")
    work_dir.mkdir(exist_ok=True)
    os.chdir(work_dir)

    # Copy repository
    repo_src = Path("/tmp/chatterbox-finetuning")
    for item in repo_src.glob("*"):
        if item.is_file():
            shutil.copy(item, work_dir / item.name)
        elif item.is_dir() and item.name not in ['.git', '__pycache__']:
            shutil.copytree(item, work_dir / item.name, dirs_exist_ok=True)

    print(f"\n✓ Working directory: {work_dir}")

    # Copy dataset
    if dataset_path:
        dataset_src = Path(dataset_path)
        dataset_dst = work_dir / "MyTTSDataset"
        if dataset_src.exists():
            shutil.copytree(dataset_src, dataset_dst, dirs_exist_ok=True)
            print(f"✓ Copied dataset to {dataset_dst}")

    # Copy Bengali tokenizer
    bangla_tok_src = Path(DATA_PATH) / "bangla_tokenizer" / "tokenizer.json"
    pretrained_dir = work_dir / "pretrained_models"
    pretrained_dir.mkdir(exist_ok=True)

    if bangla_tok_src.exists():
        shutil.copy(bangla_tok_src, pretrained_dir / "tokenizer.json")
        print(f"✓ Copied Bengali tokenizer")
    else:
        print("⚠️  Bengali tokenizer not found, will use default")

    # Update config.py with Bengali vocab size
    config_file = work_dir / "src" / "config.py"
    if config_file.exists():
        config_content = config_file.read_text()
        # Replace vocab size
        config_content = config_content.replace(
            "new_vocab_size: int = 2454",
            f"new_vocab_size: int = {BANGLA_VOCAB_SIZE}"
        )
        # Update epochs for faster training
        config_content = config_content.replace(
            "num_epochs: int = 250",
            "num_epochs: int = 100"  # Faster training
        )
        # Increase batch size for H100
        config_content = config_content.replace(
            "batch_size: int = 4",
            "batch_size: int = 16"
        )
        config_file.write_text(config_content)
        print(f"✓ Updated config: vocab_size={BANGLA_VOCAB_SIZE}, epochs=100, batch=16")

    # Update inference.py with Bengali vocab size
    inference_file = work_dir / "inference.py"
    if inference_file.exists():
        inference_content = inference_file.read_text()
        # Find and replace NEW_VOCAB_SIZE
        import re
        inference_content = re.sub(
            r'NEW_VOCAB_SIZE\s*=\s*\d+',
            f'NEW_VOCAB_SIZE = {BANGLA_VOCAB_SIZE}',
            inference_content
        )
        inference_file.write_text(inference_content)
        print(f"✓ Updated inference.py: NEW_VOCAB_SIZE={BANGLA_VOCAB_SIZE}")

    # Step 1: Download pretrained models
    print("\n" + "=" * 70)
    print("  [1/3] Downloading Pretrained Models")
    print("=" * 70)

    import subprocess
    result = subprocess.run(
        [sys.executable, "setup.py"],
        capture_output=True,
        text=True,
        cwd=work_dir
    )

    print(result.stdout)
    if result.returncode != 0:
        print(f"Setup error: {result.stderr}")
        # Continue anyway - models might already be downloaded

    # Step 2: Run preprocessing
    print("\n" + "=" * 70)
    print("  [2/3] Preprocessing Dataset")
    print("=" * 70)
    print("This extracts speaker embeddings and acoustic tokens...")

    # Import and run preprocessing
    from src.config import TrainConfig
    from src.preprocess import preprocess_dataset

    config = TrainConfig()
    print(f"\n✓ Config loaded:")
    print(f"  - Dataset: {config.csv_path}")
    print(f"  - Vocab size: {config.new_vocab_size}")
    print(f"  - Batch size: {config.batch_size}")
    print(f"  - Epochs: {config.num_epochs}")

    if config.preprocess:
        preprocess_dataset(config)
        print("✓ Preprocessing complete")

    # Step 3: Train the model
    print("\n" + "=" * 70)
    print("  [3/3] Training Chatterbox T3 Model")
    print("=" * 70)

    from src.train_t3 import train_t3

    try:
        train_t3(config)
        print("\n✓ Training complete!")

        # Copy output to Modal volume
        output_dir = work_dir / "chatterbox_output"
        if output_dir.exists():
            model_output = Path(MODEL_PATH) / "bangla_chatterbox"
            model_output.mkdir(parents=True, exist_ok=True)

            for item in output_dir.glob("*"):
                if item.is_file():
                    shutil.copy(item, model_output / item.name)

            # Also copy tokenizer
            shutil.copy(pretrained_dir / "tokenizer.json", model_output / "tokenizer.json")

            model_volume.commit()
            print(f"\n✓ Model saved to Modal volume: {model_output}")

            return str(model_output)

    except Exception as e:
        print(f"\n✗ Training failed: {e}")
        import traceback
        traceback.print_exc()
        raise


@app.function(
    image=image,
    volumes={DATA_PATH: audio_volume},
)
def upload_tokenizer():
    """Upload Bengali tokenizer to volume"""
    from pathlib import Path
    import shutil

    local_tokenizer = Path("bangla_tokenizer/tokenizer.json")
    if not local_tokenizer.exists():
        print("❌ Local tokenizer not found!")
        print("Run: python3 create_bangla_tokenizer.py")
        return False

    # Copy to volume
    volume_dir = Path(DATA_PATH) / "bangla_tokenizer"
    volume_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy(local_tokenizer, volume_dir / "tokenizer.json")
    audio_volume.commit()

    print(f"✓ Uploaded tokenizer to volume: {volume_dir}/tokenizer.json")
    return True


@app.local_entrypoint()
def main():
    """Main training pipeline"""

    print("🚀 Complete Bangla Chatterbox TTS Training")
    print("=" * 70)
    print(f"Using gokhaneraslan/chatterbox-finetuning repository")
    print(f"Bengali vocabulary size: {BANGLA_VOCAB_SIZE}")
    print("=" * 70)

    # Step 1: Upload tokenizer
    print("\n[Step 1/3] Uploading Bengali tokenizer...")
    if not upload_tokenizer.remote():
        print("\n❌ Failed to upload tokenizer")
        return

    # Step 2: Prepare dataset
    print("\n[Step 2/3] Preparing dataset in LJSpeech format...")
    dataset_path, count = prepare_dataset_ljspeech_format.remote()

    if not dataset_path:
        print("\n❌ Dataset preparation failed")
        return

    print(f"✓ Dataset ready: {count:,} samples")

    # Step 3: Train
    print("\n[Step 3/3] Training Chatterbox with Bengali support...")
    print("This will take several hours on H100 GPU...")
    print("=" * 70)

    try:
        model_path = train_bangla_chatterbox.remote(dataset_path)

        print("\n" + "=" * 70)
        print("  🎉 Training Complete!")
        print("=" * 70)
        print(f"\nModel saved to: {model_path}")
        print(f"Vocabulary: {BANGLA_VOCAB_SIZE} Bengali tokens")
        print("\nNext: Test with Bengali text generation")

    except Exception as e:
        print(f"\n❌ Training failed: {e}")


if __name__ == "__main__":
    main()
