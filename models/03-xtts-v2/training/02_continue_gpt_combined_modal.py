"""
XTTS GPT Fine-tuning with Combined Dataset on Modal

Combines:
- audio_output (249,819 files) with audio_mapping_merged.csv
- TTS-Audio-Dataset (74,492 files after excluding kollol after wavs_0030) with metadata.csv

Starting checkpoint: checkpoint_406000.pth
New volume: xtts-gpt-combined-checkpoints
Batch size: 12, Epochs: 10
"""

import modal
from pathlib import Path
import os

# Create Modal app
app = modal.App("xtts-gpt-combined-finetune")

# Volumes
base_model_volume = modal.Volume.from_name("xtts-finetune-data")  # Has checkpoint_406000.pth
new_checkpoint_volume = modal.Volume.from_name("xtts-gpt-combined-checkpoints", create_if_missing=True)  # New volume for outputs
pipeline_volume = modal.Volume.from_name("xtts-bangla-volume")  # Has XTTS pipeline

# GPU configuration
GPU_CONFIG = "H100"

# Training configuration
NUM_EPOCHS = 10
BATCH_SIZE = 12
GRAD_ACCUMULATION = 4
LEARNING_RATE = 5e-6
SAVE_STEP = 2000
LANGUAGE = "en"  # TTS library uses "en" for training, model processes Bangla via vocab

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
            "TTS==0.22.0",
        )
        .run_commands(
            "python -m spacy download en_core_web_sm",
        )
    )

image = build_xtts_image()

# Paths in Modal
DATASET_PATH = "/combined_data/dataset"
MODEL_PATH = "/combined_data/model"
CHECKPOINT_PATH = "/combined_data/checkpoints"


@app.function(
    image=image,
    volumes={
        "/base_data": base_model_volume,
        "/combined_data": new_checkpoint_volume,
    },
    timeout=3600,
)
def prepare_model_files():
    """Copy model files from existing volume to new combined volume"""
    import shutil
    from pathlib import Path

    print("=" * 80)
    print("STEP 1: Preparing Model Files for Combined Training")
    print("=" * 80)

    base_model_volume.reload()
    new_checkpoint_volume.reload()

    # Create directories
    model_dir = Path(MODEL_PATH)
    dataset_dir = Path(DATASET_PATH)
    checkpoint_dir = Path(CHECKPOINT_PATH)

    model_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / "wavs").mkdir(exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Copy model files from base volume
    base_model_dir = Path("/base_data/model")

    print("\n📁 Copying model files...")

    files_to_copy = ["config.json", "vocab.json", "dvae.pth", "mel_stats.pth",
                     "reference_audio.wav", "speakers_xtts.pth"]

    for fname in files_to_copy:
        src = base_model_dir / fname
        if src.exists():
            dest = model_dir / fname
            shutil.copy2(src, dest)
            size_mb = src.stat().st_size / (1024 * 1024)
            print(f"  ✅ {fname} ({size_mb:.2f} MB)")
        else:
            print(f"  ⚠️ {fname} not found in base model")

    # Copy checkpoint_406000.pth
    checkpoint_src = None
    for subdir in Path("/base_data/checkpoints/gpt").glob("GPT_XTTS_*"):
        possible = subdir / "checkpoint_406000.pth"
        if possible.exists():
            checkpoint_src = possible
            break

    if checkpoint_src is None:
        # Also check for direct path
        possible = Path("/base_data/checkpoints/gpt/checkpoint_406000.pth")
        if possible.exists():
            checkpoint_src = possible

    if checkpoint_src:
        dest = model_dir / "checkpoint_406000.pth"
        shutil.copy2(checkpoint_src, dest)
        size_mb = checkpoint_src.stat().st_size / (1024 * 1024)
        print(f"  ✅ checkpoint_406000.pth ({size_mb:.2f} MB)")
    else:
        # List available checkpoints
        print("\n❌ checkpoint_406000.pth not found!")
        print("Available checkpoints:")
        for ckpt in Path("/base_data/checkpoints/gpt").rglob("*.pth"):
            print(f"  - {ckpt}")
        raise FileNotFoundError("checkpoint_406000.pth not found")

    new_checkpoint_volume.commit()

    print("\n✅ Model files prepared!")
    return True


@app.function(
    image=image,
    volumes={"/combined_data": new_checkpoint_volume},
    timeout=14400,  # 4 hours
)
def upload_audio_batch(batch_data: list):
    """Upload batch of audio files"""
    from pathlib import Path

    new_checkpoint_volume.reload()

    wavs_dir = Path(DATASET_PATH) / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    uploaded = 0
    for audio_name, audio_bytes in batch_data:
        try:
            audio_path = wavs_dir / audio_name
            with open(audio_path, 'wb') as f:
                f.write(audio_bytes)
            uploaded += 1
        except Exception as e:
            print(f"Error: {audio_name}: {e}")

    new_checkpoint_volume.commit()
    return uploaded


@app.function(
    image=image,
    volumes={"/combined_data": new_checkpoint_volume},
    timeout=3600,
)
def create_metadata(metadata_lines: list):
    """Create metadata_train.csv and metadata_eval.csv"""
    import random
    from pathlib import Path

    new_checkpoint_volume.reload()

    dataset_dir = Path(DATASET_PATH)
    wavs_dir = dataset_dir / "wavs"

    print(f"\n📝 Creating metadata from {len(metadata_lines)} entries...")

    # Get uploaded files
    uploaded_files = set(f.name for f in wavs_dir.glob("*.wav"))
    print(f"  Found {len(uploaded_files)} audio files")

    # Filter and format metadata
    speaker = "bangla_speaker"
    valid_lines = []

    for line in metadata_lines:
        parts = line.strip().split("|")
        if len(parts) >= 2:
            audio_name = parts[0]
            text = parts[1]
            if audio_name in uploaded_files:
                valid_lines.append(f"wavs/{audio_name}|{text}|{speaker}")

    print(f"  Valid entries: {len(valid_lines)}")

    # Shuffle and split 90/10
    random.seed(42)
    random.shuffle(valid_lines)

    split_idx = int(len(valid_lines) * 0.9)
    train_lines = valid_lines[:split_idx]
    eval_lines = valid_lines[split_idx:]

    # Write files
    train_csv = dataset_dir / "metadata_train.csv"
    eval_csv = dataset_dir / "metadata_eval.csv"

    with open(train_csv, 'w', encoding='utf-8') as f:
        f.write('\n'.join(train_lines))

    with open(eval_csv, 'w', encoding='utf-8') as f:
        f.write('\n'.join(eval_lines))

    new_checkpoint_volume.commit()

    print(f"\n✅ Metadata created:")
    print(f"  Train: {len(train_lines)} samples")
    print(f"  Eval: {len(eval_lines)} samples")

    return len(train_lines), len(eval_lines)


@app.function(
    image=image,
    gpu=GPU_CONFIG,
    volumes={
        "/combined_data": new_checkpoint_volume,
        "/pipeline": pipeline_volume,
    },
    timeout=86400,  # 24 hours max allowed
)
def train_gpt(
    num_epochs: int = NUM_EPOCHS,
    batch_size: int = BATCH_SIZE,
    grad_accumulation: int = GRAD_ACCUMULATION,
    learning_rate: float = LEARNING_RATE,
    save_step: int = SAVE_STEP,
):
    """
    Fine-tune GPT model using XTTS pipeline's train_gpt_xtts.py
    Continues from checkpoint_406000.pth
    """
    import os
    import subprocess
    from pathlib import Path
    from datetime import datetime

    print("=" * 80)
    print("XTTS GPT FINE-TUNING - COMBINED DATASET")
    print(f"Started: {datetime.now()}")
    print("=" * 80)

    new_checkpoint_volume.reload()
    pipeline_volume.reload()

    # Paths
    model_dir = Path(MODEL_PATH)
    dataset_dir = Path(DATASET_PATH)
    output_dir = Path(CHECKPOINT_PATH) / "gpt"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Pipeline script path
    pipeline_dir = Path("/pipeline/data/xtts-pipeline")

    checkpoint_path = model_dir / "checkpoint_406000.pth"
    config_path = model_dir / "config.json"
    vocab_path = model_dir / "vocab.json"

    train_csv = dataset_dir / "metadata_train.csv"
    eval_csv = dataset_dir / "metadata_eval.csv"

    # Verify files
    print("\n📁 Checking files...")
    for f, name in [(checkpoint_path, "Checkpoint"), (config_path, "Config"),
                    (vocab_path, "Vocab"), (train_csv, "Train CSV"), (eval_csv, "Eval CSV")]:
        if f.exists():
            size = f.stat().st_size / (1024 * 1024)
            print(f"  ✅ {name}: {size:.2f} MB")
        else:
            raise FileNotFoundError(f"{name} not found: {f}")

    # Check pipeline script
    train_script = pipeline_dir / "train_gpt_xtts.py"
    if not train_script.exists():
        raise FileNotFoundError(f"Training script not found: {train_script}")
    print(f"  ✅ Pipeline script: {train_script}")

    # Count samples
    with open(train_csv) as f:
        train_count = sum(1 for l in f if l.strip())
    with open(eval_csv) as f:
        eval_count = sum(1 for l in f if l.strip())

    print(f"\n📊 Dataset: {train_count} train, {eval_count} eval")

    print(f"\n⚙️ Training Config:")
    print(f"  Epochs: {num_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Grad accumulation: {grad_accumulation}")
    print(f"  Effective batch: {batch_size * grad_accumulation}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Save step: {save_step}")
    print(f"  GPU: H100")

    # Fix hardcoded paths in train_gpt_xtts.py
    print("\n🔧 Fixing paths in training script...")
    with open(train_script, 'r') as f:
        script_content = f.read()

    # Replace hardcoded paths with our model paths
    script_content = script_content.replace(
        'TOKENIZER_FILE="/data/data/checkpoints/gpt/GPT_XTTS_FT-December-28-2025_01+12PM-0000000/vocab.json"',
        f'TOKENIZER_FILE="{vocab_path}"'
    )
    script_content = script_content.replace(
        'XTTS_CONFIG_FILE="/data/data/checkpoints/gpt/GPT_XTTS_FT-December-28-2025_01+12PM-0000000/config.json"',
        f'XTTS_CONFIG_FILE="{config_path}"'
    )
    script_content = script_content.replace(
        'restore_path="/data/data/checkpoints/gpt/GPT_XTTS_FT-December-28-2025_01+12PM-0000000/checkpoint_136000.pth"',
        f'restore_path="{checkpoint_path}"'
    )

    # Write modified script
    modified_script = output_dir / "train_gpt_xtts_modified.py"
    with open(modified_script, 'w') as f:
        f.write(script_content)
    print(f"  ✅ Modified script saved to: {modified_script}")
    print(f"  ✅ restore_path -> {checkpoint_path}")

    # Change to pipeline directory
    os.chdir(pipeline_dir)
    import sys
    sys.path.insert(0, str(pipeline_dir))

    # Prepare metadatas parameter
    metadatas = f"{train_csv},{eval_csv},{LANGUAGE}"

    cmd = [
        "python", str(modified_script),
        f"--output_path={output_dir}/",
        f"--metadatas={metadatas}",
        f"--num_epochs={num_epochs}",
        f"--batch_size={batch_size}",
        f"--grad_acumm={grad_accumulation}",
        f"--max_text_length=400",
        f"--max_audio_length=330750",
        f"--weight_decay=1e-2",
        f"--lr={learning_rate}",
        f"--save_step={save_step}",
    ]

    print(f"\n🚀 Starting GPT training...\n")
    print(f"Command: {' '.join(cmd)}\n")
    print("=" * 80)

    # Run training with live output
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    # Stream output and commit volume on checkpoint saves
    last_commit_step = 0

    for line in process.stdout:
        print(line, end='')

        # Detect checkpoint saves
        if "CHECKPOINT :" in line:
            print("\n📦 Checkpoint saved! Committing to volume...")
            new_checkpoint_volume.commit()
            print("✅ Volume committed - checkpoint is now downloadable!")

        # Also commit every 5000 steps as backup
        if "STEP:" in line and "GLOBAL_STEP:" in line:
            try:
                step_str = line.split("STEP:")[1].split("/")[0].strip()
                step_count = int(step_str)

                if step_count > 0 and step_count % 5000 == 0 and step_count != last_commit_step:
                    print(f"\n📦 Committing volume at step {step_count}...")
                    new_checkpoint_volume.commit()
                    print("✅ Volume committed!")
                    last_commit_step = step_count
            except:
                pass

    process.wait()

    if process.returncode == 0:
        print("\n✅ Training completed successfully!")
    else:
        print("\n❌ Training failed!")

    # Always commit final state
    print("\n📦 Committing final checkpoints...")
    new_checkpoint_volume.commit()

    # List checkpoints
    print("\n💾 Saved checkpoints:")
    checkpoints = list(output_dir.rglob("*.pth"))
    for ckpt in sorted(checkpoints):
        size_mb = ckpt.stat().st_size / (1024 * 1024)
        print(f"  - {ckpt.name} ({size_mb:.2f} MB)")

    print(f"\n📊 Total checkpoints: {len(checkpoints)}")
    print("\n📥 Download command:")
    print("  modal volume get xtts-gpt-combined-checkpoints /combined_data/checkpoints ./combined_checkpoints")

    return str(output_dir)


@app.function(
    image=image,
    volumes={"/combined_data": new_checkpoint_volume},
    timeout=600,
)
def list_checkpoints():
    """List all saved checkpoints"""
    from pathlib import Path

    new_checkpoint_volume.reload()

    print("\n" + "=" * 80)
    print("SAVED CHECKPOINTS")
    print("=" * 80)

    checkpoint_dir = Path(CHECKPOINT_PATH)

    if not checkpoint_dir.exists():
        print("No checkpoints directory found.")
        return []

    checkpoints = list(checkpoint_dir.rglob("*.pth"))

    if not checkpoints:
        print("No checkpoints found.")
        return []

    for ckpt in sorted(checkpoints):
        size_mb = ckpt.stat().st_size / (1024 * 1024)
        print(f"  📦 {ckpt.relative_to(checkpoint_dir)} ({size_mb:.2f} MB)")

    print(f"\nTotal: {len(checkpoints)} checkpoints")
    print("\n📥 Download:")
    print("  modal volume get xtts-gpt-combined-checkpoints /combined_data/checkpoints ./combined_checkpoints")

    return [str(c) for c in checkpoints]


@app.local_entrypoint()
def main(
    action: str = "train",
    num_epochs: int = NUM_EPOCHS,
    batch_size: int = BATCH_SIZE,
):
    """
    Combined dataset GPT fine-tuning

    Actions:
        upload: Upload combined dataset to Modal volume
        train: Start GPT training (runs after upload)
        list: List saved checkpoints

    Examples:
        modal run finetune_gpt_combined.py --action upload
        modal run finetune_gpt_combined.py --action train --batch-size 12 --num-epochs 10
        modal run finetune_gpt_combined.py --action list
    """
    import os

    if action == "upload":
        print("\n" + "=" * 80)
        print("UPLOADING COMBINED DATASET TO MODAL")
        print("=" * 80)

        # Step 1: Prepare model files
        print("\n📁 Step 1: Preparing model files...")
        prepare_model_files.remote()

        # Step 2: Load and process both datasets
        print("\n📁 Step 2: Loading dataset mappings...")

        # Load audio_output mapping
        audio_output_dir = "/home/bs00728/TTSdata-Generation/audio_output"
        audio_mapping_file = "/home/bs00728/TTSdata-Generation/audio_mapping_merged.csv"

        # Load TTS-Audio-Dataset mapping (filter kollol after wavs_0030)
        tts_dataset_dir = "/home/bs00728/TTSdata-Generation/TTS-Audio-Dataset"
        tts_metadata_file = "/home/bs00728/TTSdata-Generation/TTS-Audio-Dataset/metadata.csv"

        combined_metadata = []
        audio_files_to_upload = []

        # Process audio_output
        print("\n📂 Processing audio_output...")
        if os.path.exists(audio_mapping_file):
            with open(audio_mapping_file, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split('|')
                    if len(parts) >= 2:
                        audio_name = parts[0]
                        text = parts[1]

                        # Find audio file in batch folders
                        for batch_folder in os.listdir(audio_output_dir):
                            batch_path = os.path.join(audio_output_dir, batch_folder)
                            if os.path.isdir(batch_path):
                                audio_path = os.path.join(batch_path, audio_name)
                                if os.path.exists(audio_path):
                                    audio_files_to_upload.append((audio_name, audio_path))
                                    combined_metadata.append(f"{audio_name}|{text}")
                                    break

            print(f"  Found {len([m for m in combined_metadata if m])} entries from audio_output")

        # Process TTS-Audio-Dataset (excluding kollol after wavs_0030)
        print("\n📂 Processing TTS-Audio-Dataset (excluding kollol after wavs_0030)...")
        tts_count = 0
        excluded_kollol = 0

        if os.path.exists(tts_metadata_file):
            with open(tts_metadata_file, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split('|')
                    if len(parts) >= 2:
                        rel_path = parts[0]  # e.g., wavs_0000/gcp_000000.wav
                        text = parts[1]
                        speaker = parts[2] if len(parts) > 2 else ""

                        # Extract folder number
                        folder = rel_path.split('/')[0]  # wavs_XXXX
                        folder_num = int(folder.replace('wavs_', ''))

                        # Exclude kollol data after wavs_0030
                        if folder_num > 30 and speaker.lower() == 'kollol':
                            excluded_kollol += 1
                            continue

                        # Construct audio path
                        audio_path = os.path.join(tts_dataset_dir, rel_path)
                        if os.path.exists(audio_path):
                            # Use unique name to avoid conflicts
                            audio_name = rel_path.replace('/', '_')
                            audio_files_to_upload.append((audio_name, audio_path))
                            combined_metadata.append(f"{audio_name}|{text}")
                            tts_count += 1

            print(f"  Found {tts_count} entries from TTS-Audio-Dataset")
            print(f"  Excluded {excluded_kollol} kollol entries after wavs_0030")

        print(f"\n📊 Combined dataset: {len(combined_metadata)} entries")
        print(f"   Audio files to upload: {len(audio_files_to_upload)}")

        # Step 3: Upload audio files in batches
        print("\n📤 Step 3: Uploading audio files...")

        BATCH_SIZE_UPLOAD = 500
        total_uploaded = 0

        for i in range(0, len(audio_files_to_upload), BATCH_SIZE_UPLOAD):
            batch = audio_files_to_upload[i:i + BATCH_SIZE_UPLOAD]
            batch_data = []

            for audio_name, audio_path in batch:
                try:
                    with open(audio_path, 'rb') as f:
                        audio_bytes = f.read()
                    batch_data.append((audio_name, audio_bytes))
                except Exception as e:
                    print(f"  Error reading {audio_path}: {e}")

            if batch_data:
                uploaded = upload_audio_batch.remote(batch_data)
                total_uploaded += uploaded
                print(f"  Uploaded batch {i // BATCH_SIZE_UPLOAD + 1}: {uploaded} files (Total: {total_uploaded})")

        print(f"\n✅ Uploaded {total_uploaded} audio files")

        # Step 4: Create metadata
        print("\n📝 Step 4: Creating metadata...")
        train_count, eval_count = create_metadata.remote(combined_metadata)

        print("\n" + "=" * 80)
        print("✅ UPLOAD COMPLETE!")
        print(f"   Total audio files: {total_uploaded}")
        print(f"   Train samples: {train_count}")
        print(f"   Eval samples: {eval_count}")
        print("\n📥 To start training:")
        print("   modal run finetune_gpt_combined.py --action train --batch-size 12 --num-epochs 10")
        print("=" * 80)

    elif action == "train":
        print("\n" + "=" * 80)
        print("STARTING GPT FINE-TUNING")
        print(f"Batch size: {batch_size}, Epochs: {num_epochs}")
        print("=" * 80)

        result = train_gpt.remote(
            num_epochs=num_epochs,
            batch_size=batch_size,
        )
        print(f"\n✅ Training complete! Output: {result}")

    elif action == "list":
        list_checkpoints.remote()

    else:
        print(f"Unknown action: {action}")
        print("Available actions: upload, train, list")
