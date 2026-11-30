"""
Complete Modal script for XTTS-V2 fine-tuning with all training stages

CHECKPOINT FLOW:
================
Step 1: Download Pretrained Model
    ↓ (pretrained model.pth, dvae.pth, vocab.json, config.json)
Step 2: Extend Vocabulary
    ↓ (updated vocab.json, config.json with Bangla tokens)
Step 3: Train DVAE (Optional)
    ↓ (trained dvae.pth → OVERWRITES pretrained dvae.pth)
Step 4: Train GPT ★ USES TRAINED DVAE ★
    ↓ (Uses: trained dvae.pth from Step 3, extended vocab from Step 2)
    ↓ (Saves: best_model.pth, checkpoint_2000.pth, checkpoint_4000.pth, etc.)
Step 5: Extract GPT Latents (Optional)
    ↓ (Uses: best_model.pth from Step 4)
    ↓ (Saves: latent features for each audio)
Step 6: Train HiFi-GAN ★ USES TRAINED GPT CHECKPOINT ★
    ↓ (Uses: best_model.pth from Step 4)
    ↓ (Saves: final HiFi-GAN checkpoint)

CRITICAL: Each step uses the checkpoint from the previous step!
- GPT training automatically loads the trained DVAE from pretrained path
- HiFi-GAN training uses the GPT checkpoint from Step 4

GPU: H100 (80GB)
Epochs: Configurable (default 20 for GPT, 3 for DVAE, 100 for HiFi-GAN)
"""

import modal
from pathlib import Path
import sys

# Create Modal app
app = modal.App("xtts-bangla-complete-training")

# Create persistent volume
volume = modal.Volume.from_name("xtts-bangla-volume", create_if_missing=True)

# GPU configuration - H100
GPU_CONFIG = "H100"

# Create image with all dependencies
def build_xtts_image():
    return (
        modal.Image.debian_slim(python_version="3.10")
        .apt_install("git", "ffmpeg", "espeak-ng", "build-essential")
        .pip_install(
            "torch==2.1.0",
            "torchaudio==2.1.0",
            "transformers==4.33.0",
            "coqpit",
            "fsspec",
            "aiohttp",
            "numpy<2.0",
            "scipy",
            "librosa",
            "unidecode",
            "inflect",
            "phonemizer",
            "encodec",
            "num2words",
            "spacy",
            "gruut[de,es,fr]==2.2.3",
            "jamo",
            "pypinyin",
            "jieba",
            "mecab-python3",
            "unidic-lite",
            "pydub",
            "soundfile",
            "pandas",
            "tqdm",
            "matplotlib",
            "tensorboard",
            "trainer",
            "hangul-romanize",
            "cutlet",
            "deepspeed",
            "mutagen",
            "gruut-lang-pt",
            "bangla",
        )
        .run_commands(
            "python -m spacy download en_core_web_sm",
        )
    )

image = build_xtts_image()

# Configuration
# Note: Volume is mounted at /data, but files were uploaded to volume_root/data/*
DATASET_PATH = "/data/data/dataset-bangla"
# So actual paths are /data/data/* not /data/*
XTTS_PIPELINE_PATH = "/data/data/xtts-pipeline"
CHECKPOINT_PATH = "/data/data/checkpoints"
PRETRAINED_PATH = "/data/data/pretrained"
LANGUAGE = "bn"  # Bangla language code
EXTENDED_VOCAB_SIZE = 2000

@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=7200,  # 2 hours for download
)
def download_pretrained_model():
    """Download pretrained XTTS-V2 model"""
    import os
    import subprocess
    from pathlib import Path

    print("=" * 80)
    print("STEP 1: Downloading Pretrained XTTS-V2 Model")
    print("=" * 80)

    # Reload volume to ensure contents are visible
    volume.reload()

    # Debug: Check if volume directories exist
    print(f"\n🔍 Checking volume directories...")
    import subprocess as sp
    result = sp.run(["ls", "-la", "/data"], capture_output=True, text=True)
    print(f"Contents of /data:\n{result.stdout}")

    result2 = sp.run(["find", "/data", "-maxdepth", "2", "-type", "d"], capture_output=True, text=True)
    print(f"Directories in /data:\n{result2.stdout}")

    pretrained_dir = Path(PRETRAINED_PATH)
    pretrained_dir.mkdir(parents=True, exist_ok=True)

    # Check if pipeline exists
    if not Path(XTTS_PIPELINE_PATH).exists():
        raise FileNotFoundError(f"XTTS pipeline not found at {XTTS_PIPELINE_PATH}. Please ensure the pipeline is uploaded to Modal volume.")

    # Change to pipeline directory
    os.chdir(XTTS_PIPELINE_PATH)

    # Add pipeline to Python path
    sys.path.insert(0, str(Path(XTTS_PIPELINE_PATH).absolute()))

    print(f"\n📥 Downloading pretrained model to {pretrained_dir}...")

    # Run download script
    result = subprocess.run(
        ["python", "download_checkpoint.py", "--output_path", str(pretrained_dir)],
        capture_output=True,
        text=True
    )

    if result.returncode == 0:
        print("✅ Pretrained model downloaded successfully!")
        print(result.stdout)

        # List downloaded files
        files = list(pretrained_dir.rglob("*"))
        print(f"\n📁 Downloaded files ({len(files)} total):")

        important_files = ["model.pth", "dvae.pth", "vocab.json", "config.json", "mel_stats.pth"]
        for f in sorted(files):
            if f.is_file() and f.name in important_files:
                size_mb = f.stat().st_size / (1024 * 1024)
                print(f"  ✅ {f.name} ({size_mb:.2f} MB)")

        # Create initial checkpoint backup
        import shutil
        pretrained_checkpoint_dir = Path(CHECKPOINT_PATH) / "pretrained_original"
        pretrained_checkpoint_dir.mkdir(parents=True, exist_ok=True)

        model_files_dir = pretrained_dir / "XTTS_v2.0_original_model_files"
        if model_files_dir.exists():
            for file_name in important_files:
                src_file = model_files_dir / file_name
                if src_file.exists():
                    shutil.copy2(src_file, pretrained_checkpoint_dir / file_name)

        print(f"\n📦 Checkpoint backup created:")
        print(f"  Location: {pretrained_checkpoint_dir}/")
        print(f"  Files: {', '.join(important_files)}")

    else:
        print("❌ Error downloading pretrained model!")
        print(result.stderr)
        raise Exception("Failed to download pretrained model")

    volume.commit()
    return str(pretrained_dir)

@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=3600,  # 1 hour
)
def extend_vocabulary():
    """Extend vocabulary for Bangla language"""
    import os
    import subprocess
    import shutil
    from pathlib import Path

    print("=" * 80)
    print("STEP 2: Extending Vocabulary for Bangla")
    print("=" * 80)

    # Change to pipeline directory
    os.chdir(XTTS_PIPELINE_PATH)
    sys.path.insert(0, str(Path(XTTS_PIPELINE_PATH).absolute()))

    metadata_path = Path(DATASET_PATH) / "metadata_train.csv"

    if not metadata_path.exists():
        raise FileNotFoundError(f"Training metadata not found at {metadata_path}")

    print(f"\n📝 Using metadata: {metadata_path}")
    print(f"🌍 Language: {LANGUAGE}")
    print(f"📊 Extended vocabulary size: {EXTENDED_VOCAB_SIZE}")

    cmd = [
        "python", "extend_vocab_config.py",
        f"--output_path={PRETRAINED_PATH}/",
        f"--metadata_path={metadata_path}",
        f"--language={LANGUAGE}",
        f"--extended_vocab_size={EXTENDED_VOCAB_SIZE}"
    ]

    print(f"\n🚀 Running: {' '.join(cmd)}\n")

    result = subprocess.run(cmd, capture_output=True, text=True)

    print(result.stdout)

    if result.returncode == 0:
        print("✅ Vocabulary extended successfully!")

        # Verify extended vocab files
        vocab_file = Path(PRETRAINED_PATH) / "XTTS_v2.0_original_model_files" / "vocab.json"
        config_file = Path(PRETRAINED_PATH) / "XTTS_v2.0_original_model_files" / "config.json"

        if vocab_file.exists() and config_file.exists():
            vocab_size_kb = vocab_file.stat().st_size / 1024
            config_size_kb = config_file.stat().st_size / 1024
            print(f"\n💾 Extended vocabulary files:")
            print(f"  ✅ vocab.json ({vocab_size_kb:.2f} KB)")
            print(f"  ✅ config.json ({config_size_kb:.2f} KB)")

            # Create backup/checkpoint of extended vocabulary
            vocab_checkpoint_dir = Path(CHECKPOINT_PATH) / "vocab_extended"
            vocab_checkpoint_dir.mkdir(parents=True, exist_ok=True)

            shutil.copy2(vocab_file, vocab_checkpoint_dir / "vocab.json")
            shutil.copy2(config_file, vocab_checkpoint_dir / "config.json")

            print(f"\n📦 Checkpoint saved:")
            print(f"  Location: {vocab_checkpoint_dir}/")
            print(f"  Files: vocab.json, config.json")
        else:
            print("  ⚠️ Warning: Expected files not found")

    else:
        print("❌ Error extending vocabulary!")
        print(result.stderr)
        raise Exception("Failed to extend vocabulary")

    volume.commit()
    return True

@app.function(
    image=image,
    gpu=GPU_CONFIG,
    volumes={"/data": volume},
    timeout=86400,  # 24 hours (Modal maximum)
)
def train_dvae(
    num_epochs: int = 3,
    batch_size: int = 512,
    learning_rate: float = 5e-6,
):
    """Fine-tune DVAE (optional but recommended for <20 hours of data)"""
    import os
    import subprocess
    from pathlib import Path

    print("=" * 80)
    print("STEP 3: Fine-tuning DVAE")
    print("=" * 80)

    os.chdir(XTTS_PIPELINE_PATH)
    sys.path.insert(0, str(Path(XTTS_PIPELINE_PATH).absolute()))

    train_csv = Path(DATASET_PATH) / "metadata_train.csv"
    eval_csv = Path(DATASET_PATH) / "metadata_eval.csv"

    # DVAE script expects output_path to point to pretrained model location
    # It will save checkpoints at: output_path/XTTS_v2.0_original_model_files/dvae.pth
    pretrained_path = Path(PRETRAINED_PATH)
    checkpoint_path = Path(CHECKPOINT_PATH) / "dvae"
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    print(f"\n⚙️ Training Configuration:")
    print(f"  Epochs: {num_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Language: {LANGUAGE}")
    print(f"  GPU: H100")
    print(f"  Pretrained model: {pretrained_path}")

    cmd = [
        "python", "train_dvae_xtts.py",
        f"--output_path={pretrained_path}/",
        f"--train_csv_path={train_csv}",
        f"--eval_csv_path={eval_csv}",
        f"--language={LANGUAGE}",
        f"--num_epochs={num_epochs}",
        f"--batch_size={batch_size}",
        f"--lr={learning_rate}",
    ]

    print(f"\n🚀 Starting DVAE training...\n")
    print(f"Command: {' '.join(cmd)}\n")

    # Run training
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    # Stream output
    for line in process.stdout:
        print(line, end='')

    process.wait()

    if process.returncode == 0:
        print("\n✅ DVAE training completed successfully!")

        # DVAE checkpoint is saved at pretrained_path/XTTS_v2.0_original_model_files/dvae.pth
        dvae_checkpoint = pretrained_path / "XTTS_v2.0_original_model_files" / "dvae.pth"
        mel_norm_file = pretrained_path / "XTTS_v2.0_original_model_files" / "mel_stats.pth"

        if dvae_checkpoint.exists():
            size_mb = dvae_checkpoint.stat().st_size / (1024 * 1024)
            print(f"\n💾 DVAE checkpoint saved:")
            print(f"  Primary location: {dvae_checkpoint} ({size_mb:.2f} MB)")

            # Also copy to checkpoint directory for backup
            import shutil
            dvae_backup_dir = checkpoint_path / "final"
            dvae_backup_dir.mkdir(parents=True, exist_ok=True)

            shutil.copy2(dvae_checkpoint, dvae_backup_dir / "dvae.pth")
            if mel_norm_file.exists():
                shutil.copy2(mel_norm_file, dvae_backup_dir / "mel_stats.pth")

            print(f"\n📦 Checkpoint backup:")
            print(f"  Location: {dvae_backup_dir}/")
            print(f"  Files: dvae.pth, mel_stats.pth")
            print(f"\n⚠️ Note: DVAE checkpoint at pretrained path will be used by GPT training")
        else:
            print(f"\n⚠️ Warning: Expected checkpoint not found at {dvae_checkpoint}")

    else:
        print("\n❌ DVAE training failed!")
        raise Exception("DVAE training failed")

    volume.commit()
    return str(pretrained_path)

@app.function(
    image=image,
    gpu=GPU_CONFIG,
    volumes={"/data": volume},
    timeout=86400,  # 24 hours (Modal maximum)
)
def train_gpt(
    num_epochs: int = 20,
    batch_size: int = 8,
    grad_accumulation: int = 4,
    learning_rate: float = 5e-6,
    max_text_length: int = 400,
    max_audio_length: int = 330750,
    weight_decay: float = 1e-2,
    save_step: int = 2000,
):
    """
    Fine-tune GPT model - Main training step

    This will use:
    - Trained DVAE checkpoint from previous step (if DVAE training was done)
    - Extended vocabulary from step 2
    - Pretrained XTTS GPT model as base
    """
    import os
    import subprocess
    from pathlib import Path

    print("=" * 80)
    print("STEP 4: Fine-tuning GPT (Main Model)")
    print("=" * 80)

    os.chdir(XTTS_PIPELINE_PATH)
    sys.path.insert(0, str(Path(XTTS_PIPELINE_PATH).absolute()))

    # Fix hardcoded paths in train_gpt_xtts.py
    print("\n🔧 Fixing hardcoded paths in training script...")
    train_script = Path(XTTS_PIPELINE_PATH) / "train_gpt_xtts.py"
    with open(train_script, 'r') as f:
        script_content = f.read()

    # Replace hardcoded paths with proper paths
    pretrained_path = f"{PRETRAINED_PATH}/XTTS_v2.0_original_model_files"
    script_content = script_content.replace(
        'TOKENIZER_FILE="checkpoints/XTTS_v2.0_original_model_files/vocab.json"',
        f'TOKENIZER_FILE="{pretrained_path}/vocab.json"'
    )
    script_content = script_content.replace(
        'XTTS_CONFIG_FILE= "checkpoints/GPT_XTTS_FT-August-21-2025_03+57PM-8e59ec3/config.json"',
        f'XTTS_CONFIG_FILE="{pretrained_path}/config.json"'
    )
    script_content = script_content.replace(
        'XTTS_CHECKPOINT="checkpoints/GPT_XTTS_FT-August-21-2025_03+57PM-8e59ec3/best_model.pth"',
        f'XTTS_CHECKPOINT="{pretrained_path}/model.pth"'
    )

    with open(train_script, 'w') as f:
        f.write(script_content)
    print("✅ Training script paths fixed")

    train_csv = Path(DATASET_PATH) / "metadata_train.csv"
    eval_csv = Path(DATASET_PATH) / "metadata_eval.csv"
    output_path = Path(CHECKPOINT_PATH) / "gpt"
    output_path.mkdir(parents=True, exist_ok=True)

    # Check for trained DVAE checkpoint
    trained_dvae = Path(PRETRAINED_PATH) / "XTTS_v2.0_original_model_files" / "dvae.pth"
    if trained_dvae.exists():
        dvae_size_mb = trained_dvae.stat().st_size / (1024 * 1024)
        print(f"\n✅ Using trained DVAE checkpoint: {trained_dvae} ({dvae_size_mb:.2f} MB)")
    else:
        print(f"\n⚠️ Trained DVAE not found, will download pretrained DVAE")

    print(f"\n⚙️ Training Configuration:")
    print(f"  Epochs: {num_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Gradient accumulation: {grad_accumulation}")
    print(f"  Effective batch size: {batch_size * grad_accumulation}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Max text length: {max_text_length}")
    print(f"  Max audio length: {max_audio_length}")
    print(f"  Weight decay: {weight_decay}")
    print(f"  Save step: {save_step}")
    print(f"  Language: {LANGUAGE}")
    print(f"  GPU: H100 (80GB)")

    # Prepare metadatas parameter
    metadatas = f"{train_csv},{eval_csv},{LANGUAGE}"

    cmd = [
        "python", "train_gpt_xtts.py",
        f"--output_path={output_path}/",
        f"--metadatas={metadatas}",
        f"--num_epochs={num_epochs}",
        f"--batch_size={batch_size}",
        f"--grad_acumm={grad_accumulation}",
        f"--max_text_length={max_text_length}",
        f"--max_audio_length={max_audio_length}",
        f"--weight_decay={weight_decay}",
        f"--lr={learning_rate}",
        f"--save_step={save_step}",
    ]

    print(f"\n🚀 Starting GPT training...\n")
    print(f"Command: {' '.join(cmd)}\n")
    print("NOTE: GPT training will automatically use the trained DVAE checkpoint")
    print("      from the pretrained path (if available)\n")

    # Run training with live output
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    # Stream output and commit volume on checkpoint saves
    step_count = 0
    last_commit_step = 0

    for line in process.stdout:
        print(line, end='')

        # Detect checkpoint saves (the actual message from TTS Trainer)
        if "CHECKPOINT :" in line:
            print("\n📦 Checkpoint saved! Committing to volume...")
            volume.commit()
            print("✅ Volume committed - checkpoint is now downloadable!")

        # Also commit every 2000 steps as backup
        if "STEP:" in line and "GLOBAL_STEP:" in line:
            try:
                # Extract step number
                step_str = line.split("STEP:")[1].split("/")[0].strip()
                step_count = int(step_str)

                # Commit every 2000 steps
                if step_count > 0 and step_count % 2000 == 0 and step_count != last_commit_step:
                    print(f"\n📦 Committing volume at step {step_count}...")
                    volume.commit()
                    print("✅ Volume committed!")
                    last_commit_step = step_count
            except:
                pass

    process.wait()

    if process.returncode == 0:
        print("\n✅ GPT training completed successfully!")

        # List checkpoints
        checkpoints = list(output_path.rglob("best_model*.pth"))
        all_checkpoints = list(output_path.rglob("checkpoint_*.pth"))
        configs = list(output_path.rglob("config.json"))

        print(f"\n💾 Training artifacts:")
        print(f"  Best model checkpoints: {len(checkpoints)}")
        print(f"  All checkpoints: {len(all_checkpoints)}")
        print(f"  Configs: {len(configs)}")

        if checkpoints:
            print(f"\n  Best models:")
            for ckpt in sorted(checkpoints):
                size_mb = ckpt.stat().st_size / (1024 * 1024)
                print(f"    - {ckpt.name} ({size_mb:.2f} MB)")

        if all_checkpoints:
            print(f"\n  All checkpoints (first 10):")
            for ckpt in sorted(all_checkpoints)[:10]:
                size_mb = ckpt.stat().st_size / (1024 * 1024)
                print(f"    - {ckpt.name} ({size_mb:.2f} MB)")

    else:
        print("\n❌ GPT training failed!")
        raise Exception("GPT training failed")

    volume.commit()
    return str(output_path)

@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=3600,
)
def extract_gpt_latents(gpt_checkpoint_path: str):
    """
    Extract GPT latents from audio files for HiFi-GAN training
    This step is required before HiFi-GAN training
    """
    import os
    import subprocess
    from pathlib import Path

    print("=" * 80)
    print("STEP 5: Extracting GPT Latents for HiFi-GAN Training")
    print("=" * 80)

    os.chdir(XTTS_PIPELINE_PATH)
    sys.path.insert(0, str(Path(XTTS_PIPELINE_PATH).absolute()))

    gpt_checkpoint_dir = Path(gpt_checkpoint_path)
    latents_output_path = Path(CHECKPOINT_PATH) / "gpt_latents"
    latents_output_path.mkdir(parents=True, exist_ok=True)

    train_csv = Path(DATASET_PATH) / "metadata_train.csv"
    eval_csv = Path(DATASET_PATH) / "metadata_eval.csv"

    # Find the best model checkpoint
    best_model = gpt_checkpoint_dir / "best_model.pth"
    if not best_model.exists():
        # Try to find any checkpoint
        checkpoints = list(gpt_checkpoint_dir.rglob("best_model*.pth"))
        if checkpoints:
            best_model = sorted(checkpoints)[-1]
        else:
            raise FileNotFoundError(f"No GPT checkpoint found in {gpt_checkpoint_dir}")

    print(f"\n📦 Using GPT checkpoint: {best_model}")
    print(f"📁 Output latents to: {latents_output_path}")

    # Check if extract_gpt_latents.py exists
    extract_script = Path(XTTS_PIPELINE_PATH) / "extract_gpt_latents.py"

    if extract_script.exists():
        cmd = [
            "python", "extract_gpt_latents.py",
            f"--gpt_checkpoint={best_model}",
            f"--train_csv={train_csv}",
            f"--eval_csv={eval_csv}",
            f"--output_path={latents_output_path}",
            f"--language={LANGUAGE}",
        ]

        print(f"\n🚀 Extracting latents...\n")
        print(f"Command: {' '.join(cmd)}\n")

        result = subprocess.run(cmd, capture_output=True, text=True)
        print(result.stdout)

        if result.returncode == 0:
            print("✅ GPT latents extracted successfully!")
        else:
            print("❌ Error extracting latents!")
            print(result.stderr)
            raise Exception("Failed to extract GPT latents")
    else:
        print("⚠️ extract_gpt_latents.py not found, skipping latent extraction")
        print("Note: You may need to extract latents manually before HiFi-GAN training")

    volume.commit()
    return str(latents_output_path)

@app.function(
    image=image,
    gpu=GPU_CONFIG,
    volumes={"/data": volume},
    timeout=86400,  # 24 hours
)
def train_hifigan(
    gpt_checkpoint_path: str,
    num_epochs: int = 100,
    batch_size: int = 16,
    learning_rate_gen: float = 1e-4,
    learning_rate_disc: float = 1e-4,
    save_step: int = 5000,
):
    """
    Fine-tune HiFi-GAN vocoder using trained GPT checkpoint

    IMPORTANT: This step MUST use the GPT checkpoint from Step 4
    The GPT checkpoint contains the trained model that will be used
    to initialize the HiFi-GAN decoder.
    """
    import os
    import subprocess
    from pathlib import Path

    print("=" * 80)
    print("STEP 6: Fine-tuning HiFi-GAN Vocoder")
    print("=" * 80)

    os.chdir(XTTS_PIPELINE_PATH)
    sys.path.insert(0, str(Path(XTTS_PIPELINE_PATH).absolute()))

    gpt_checkpoint_dir = Path(gpt_checkpoint_path)
    output_path = Path(CHECKPOINT_PATH) / "hifigan"
    output_path.mkdir(parents=True, exist_ok=True)

    # Find the best GPT model checkpoint
    best_gpt_model = gpt_checkpoint_dir / "best_model.pth"
    if not best_gpt_model.exists():
        checkpoints = list(gpt_checkpoint_dir.rglob("best_model*.pth"))
        if checkpoints:
            best_gpt_model = sorted(checkpoints)[-1]
        else:
            raise FileNotFoundError(f"No GPT checkpoint found in {gpt_checkpoint_dir}")

    gpt_size_mb = best_gpt_model.stat().st_size / (1024 * 1024)
    print(f"\n✅ Using trained GPT checkpoint from Step 4:")
    print(f"   {best_gpt_model} ({gpt_size_mb:.2f} MB)")

    train_csv = Path(DATASET_PATH) / "metadata_train.csv"
    eval_csv = Path(DATASET_PATH) / "metadata_eval.csv"

    print(f"\n⚙️ Training Configuration:")
    print(f"  Epochs: {num_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Generator LR: {learning_rate_gen}")
    print(f"  Discriminator LR: {learning_rate_disc}")
    print(f"  Save step: {save_step}")
    print(f"  GPU: H100 (80GB)")

    # Check if train_hifigan_xtts.py exists
    hifigan_script = Path(XTTS_PIPELINE_PATH) / "train_hifigan_xtts.py"

    if hifigan_script.exists():
        cmd = [
            "python", "train_hifigan_xtts.py",
            f"--output_path={output_path}/",
            f"--gpt_checkpoint={best_gpt_model}",
            f"--train_csv={train_csv}",
            f"--eval_csv={eval_csv}",
            f"--language={LANGUAGE}",
            f"--num_epochs={num_epochs}",
            f"--batch_size={batch_size}",
            f"--lr_gen={learning_rate_gen}",
            f"--lr_disc={learning_rate_disc}",
            f"--save_step={save_step}",
        ]

        print(f"\n🚀 Starting HiFi-GAN training...\n")
        print(f"Command: {' '.join(cmd)}\n")

        # Run training with live output
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        # Stream output and commit on checkpoint saves
        for line in process.stdout:
            print(line, end='')

            if "Saving checkpoint" in line or "saving" in line.lower():
                print("\n📦 Committing checkpoint to volume...")
                volume.commit()

        process.wait()

        if process.returncode == 0:
            print("\n✅ HiFi-GAN training completed successfully!")

            # List checkpoints
            checkpoints = list(output_path.rglob("best_model*.pth"))
            all_checkpoints = list(output_path.rglob("checkpoint_*.pth"))

            print(f"\n💾 Training artifacts:")
            print(f"  Best model checkpoints: {len(checkpoints)}")
            print(f"  All checkpoints: {len(all_checkpoints)}")

            if checkpoints:
                print(f"\n  Best models:")
                for ckpt in sorted(checkpoints):
                    size_mb = ckpt.stat().st_size / (1024 * 1024)
                    print(f"    - {ckpt.name} ({size_mb:.2f} MB)")

        else:
            print("\n❌ HiFi-GAN training failed!")
            raise Exception("HiFi-GAN training failed")

    else:
        print("⚠️ train_hifigan_xtts.py not found!")
        print("HiFi-GAN training requires a custom training script.")
        print("The GPT checkpoint has been saved and can be used for inference.")
        print(f"GPT checkpoint location: {best_gpt_model}")

    volume.commit()
    return str(output_path)

@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=600,
)
def list_all_checkpoints():
    """List all saved checkpoints from training"""
    from pathlib import Path

    print("\n" + "=" * 80)
    print("ALL SAVED CHECKPOINTS")
    print("=" * 80)

    checkpoint_base = Path(CHECKPOINT_PATH)

    checkpoint_dirs = [
        ("pretrained_original", "Original pretrained model files"),
        ("vocab_extended", "Extended vocabulary for Bangla"),
        ("dvae/final", "Trained DVAE checkpoint"),
        ("gpt", "GPT training checkpoints"),
        ("gpt_latents", "GPT latent features"),
        ("hifigan", "HiFi-GAN training checkpoints"),
    ]

    total_size_mb = 0

    for dir_path, description in checkpoint_dirs:
        full_path = checkpoint_base / dir_path
        if full_path.exists():
            files = list(full_path.rglob("*.pth")) + list(full_path.rglob("*.json"))
            if files:
                dir_size_mb = sum(f.stat().st_size for f in files if f.is_file()) / (1024 * 1024)
                total_size_mb += dir_size_mb

                print(f"\n📁 {description}")
                print(f"   Location: {full_path}")
                print(f"   Files: {len(files)} | Size: {dir_size_mb:.2f} MB")

                # Show important files
                important_files = sorted([f for f in files if f.is_file()], key=lambda x: x.stat().st_size, reverse=True)[:5]
                for f in important_files:
                    size_mb = f.stat().st_size / (1024 * 1024)
                    print(f"     • {f.name} ({size_mb:.2f} MB)")

    print(f"\n" + "=" * 80)
    print(f"Total checkpoint storage: {total_size_mb:.2f} MB ({total_size_mb/1024:.2f} GB)")
    print("=" * 80)

    return True

@app.local_entrypoint()
def main(
    step: str = "all",
    epochs_dvae: int = 3,
    epochs_gpt: int = 20,
    epochs_hifigan: int = 100,
    batch_size_dvae: int = 512,
    batch_size_gpt: int = 8,
    batch_size_hifigan: int = 16,
    skip_dvae: bool = False,
    skip_hifigan: bool = False,
):
    """
    Complete XTTS-V2 fine-tuning pipeline

    Args:
        step: Which step to run (all, download, vocab, dvae, gpt, latents, hifigan)
        epochs_dvae: Number of epochs for DVAE training (default: 3)
        epochs_gpt: Number of epochs for GPT training (default: 20)
        epochs_hifigan: Number of epochs for HiFi-GAN training (default: 100)
        batch_size_dvae: Batch size for DVAE (default: 512)
        batch_size_gpt: Batch size for GPT (default: 8)
        batch_size_hifigan: Batch size for HiFi-GAN (default: 16)
        skip_dvae: Skip DVAE training (use if you have >20 hours of data)
        skip_hifigan: Skip HiFi-GAN training (GPT alone is often sufficient)
    """
    print("\n" + "=" * 80)
    print("XTTS-V2 Bangla Complete Fine-tuning Pipeline")
    print("GPU: H100 (80GB)")
    print("=" * 80)
    print("\nTraining Pipeline Steps:")
    print("  1. Download pretrained XTTS-V2 model")
    print("  2. Extend vocabulary for Bangla")
    print("  3. Fine-tune DVAE (optional)")
    print("  4. Fine-tune GPT (main training)")
    print("  5. Extract GPT latents (for HiFi-GAN)")
    print("  6. Fine-tune HiFi-GAN vocoder (optional)")
    print("=" * 80)

    if step in ["all", "download"]:
        print("\n🔽 Running: Download pretrained model")
        download_pretrained_model.remote()

    if step in ["all", "vocab"]:
        print("\n🔤 Running: Extend vocabulary")
        extend_vocabulary.remote()

    if step in ["all", "dvae"]:
        if not skip_dvae:
            print("\n🎵 Running: DVAE fine-tuning")
            train_dvae.remote(
                num_epochs=epochs_dvae,
                batch_size=batch_size_dvae,
            )
        else:
            print("\n⏭️ Skipping DVAE training (skip_dvae=True)")

    gpt_checkpoint_path = None
    if step in ["all", "gpt"]:
        print("\n🤖 Running: GPT fine-tuning")
        gpt_checkpoint_path = train_gpt.remote(
            num_epochs=epochs_gpt,
            batch_size=batch_size_gpt,
        )

    if step in ["all", "latents"]:
        if gpt_checkpoint_path is None:
            gpt_checkpoint_path = str(Path(CHECKPOINT_PATH) / "gpt")
        print("\n🔊 Running: Extract GPT latents")
        extract_gpt_latents.remote(gpt_checkpoint_path)

    if step in ["all", "hifigan"]:
        if not skip_hifigan:
            if gpt_checkpoint_path is None:
                gpt_checkpoint_path = str(Path(CHECKPOINT_PATH) / "gpt")
            print("\n🎼 Running: HiFi-GAN fine-tuning")
            train_hifigan.remote(
                gpt_checkpoint_path=gpt_checkpoint_path,
                num_epochs=epochs_hifigan,
                batch_size=batch_size_hifigan,
            )
        else:
            print("\n⏭️ Skipping HiFi-GAN training (skip_hifigan=True)")

    print("\n" + "=" * 80)
    print("✨ Training pipeline completed!")
    print("=" * 80)

    # List all saved checkpoints
    print("\n📊 Listing all saved checkpoints...")
    list_all_checkpoints.remote()

    print("\n📥 Your trained model checkpoints are saved in the Modal volume:")
    print(f"   - Pretrained (original): {CHECKPOINT_PATH}/pretrained_original/")
    print(f"   - Extended vocabulary: {CHECKPOINT_PATH}/vocab_extended/")
    print(f"   - DVAE (backup): {CHECKPOINT_PATH}/dvae/final/")
    print(f"   - DVAE (active): {PRETRAINED_PATH}/XTTS_v2.0_original_model_files/dvae.pth")
    print(f"   - GPT: {CHECKPOINT_PATH}/gpt/")
    print(f"   - HiFi-GAN: {CHECKPOINT_PATH}/hifigan/")
    print("\n📦 To download all checkpoints:")
    print("   modal volume get xtts-bangla-volume /data/checkpoints ./local-checkpoints")
    print("\n📦 To download specific checkpoint:")
    print("   modal volume get xtts-bangla-volume /data/checkpoints/gpt/best_model.pth ./best_gpt_model.pth")
    print("\n🧪 To test intermediate checkpoints:")
    print("   Download checkpoint_2000.pth, checkpoint_4000.pth, etc. from GPT training")
    print("\n💡 Checkpoint locations:")
    print("   • All checkpoints backed up to: /data/checkpoints/")
    print("   • DVAE actively used from: /data/pretrained/XTTS_v2.0_original_model_files/")
    print("   • Extended vocab at: /data/pretrained/XTTS_v2.0_original_model_files/vocab.json")
