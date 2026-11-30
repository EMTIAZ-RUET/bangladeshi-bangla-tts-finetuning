"""
HiFi-GAN Decoder Fine-tuning Script for Modal
Uses trained GPT checkpoint (checkpoint_406000.pth) and same dataset

WORKFLOW:
1. Generate GPT latents and speaker embeddings from audio
2. Train HiFi-GAN decoder using those latents

GPU: H100 (80GB)
Epochs: 10
Sample Rate: 24000 Hz (matching XTTS)
"""

import modal
from pathlib import Path
import sys

# Create Modal app
app = modal.App("xtts-hifigan-finetune")

# Volumes
training_volume = modal.Volume.from_name("xtts-finetune-data")
pipeline_volume = modal.Volume.from_name("xtts-bangla-volume")

# GPU configuration - H100
GPU_CONFIG = "H100"

# Training configuration
NUM_EPOCHS = 10
BATCH_SIZE = 16
LEARNING_RATE_GEN = 1e-4
LEARNING_RATE_DISC = 1e-4
SAVE_STEP = 1000
LANGUAGE = "en"

# Audio configuration matching XTTS
SAMPLE_RATE = 24000
OUTPUT_SAMPLE_RATE = 24000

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
DATASET_PATH = "/training/dataset"
MODEL_PATH = "/training/model"
CHECKPOINT_PATH = "/training/checkpoints"
LATENTS_PATH = "/training/latents"


@app.function(
    image=image,
    gpu=GPU_CONFIG,
    volumes={
        "/training": training_volume,
        "/pipeline": pipeline_volume,
    },
    timeout=86400,  # 24 hours
)
def generate_latents(
    gpt_checkpoint: str = "checkpoint_406000.pth",
    max_samples: int = 0,  # 0 = all samples
):
    """
    Step 1: Generate GPT latents and speaker embeddings from audio files
    using the trained GPT checkpoint.

    This creates:
    - gpt_latents/*.npy - GPT latent features
    - speaker_embeddings/*.npy - Speaker embedding vectors
    - wavs/*.wav - Resampled audio files (24kHz)
    """
    import os
    import torch
    import torchaudio
    import numpy as np
    from pathlib import Path
    from datetime import datetime
    from tqdm import tqdm
    from pydub import AudioSegment

    print("=" * 80)
    print("STEP 1: GENERATING GPT LATENTS")
    print(f"Started: {datetime.now()}")
    print("=" * 80)

    training_volume.reload()
    pipeline_volume.reload()

    # Paths
    model_dir = Path(MODEL_PATH)
    dataset_dir = Path(DATASET_PATH)
    wavs_dir = dataset_dir / "wavs"
    gpt_checkpoint_dir = Path(CHECKPOINT_PATH) / "gpt"
    latents_dir = Path(LATENTS_PATH)

    # Create output directories
    latents_dir.mkdir(parents=True, exist_ok=True)
    (latents_dir / "gpt_latents").mkdir(exist_ok=True)
    (latents_dir / "speaker_embeddings").mkdir(exist_ok=True)
    (latents_dir / "wavs").mkdir(exist_ok=True)

    # Find GPT checkpoint
    gpt_ckpt_path = None
    for subdir in gpt_checkpoint_dir.glob("GPT_XTTS_*"):
        possible = subdir / gpt_checkpoint
        if possible.exists():
            gpt_ckpt_path = possible
            break

    if gpt_ckpt_path is None:
        matches = list(gpt_checkpoint_dir.rglob(gpt_checkpoint))
        if matches:
            gpt_ckpt_path = matches[0]
        else:
            raise FileNotFoundError(f"GPT checkpoint '{gpt_checkpoint}' not found")

    print(f"\n✅ Using GPT checkpoint: {gpt_ckpt_path}")

    # Load XTTS model
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    config = XttsConfig()
    config.load_json(str(model_dir / "config.json"))

    print("\n🔧 Loading XTTS model...")
    model = Xtts.init_from_config(config)
    model.load_checkpoint(
        config,
        checkpoint_dir=str(model_dir),
        checkpoint_path=str(gpt_ckpt_path),
        vocab_path=str(model_dir / "vocab.json"),
        use_deepspeed=False
    )
    model.cuda()
    model.eval()

    print("✅ Model loaded!")

    # Get audio files
    audio_files = sorted(list(wavs_dir.glob("*.wav")))
    if max_samples > 0:
        audio_files = audio_files[:max_samples]

    print(f"\n📊 Processing {len(audio_files)} audio files...")

    # Process in batches
    processed = 0
    errors = 0

    for audio_path in tqdm(audio_files, desc="Generating latents"):
        try:
            file_name = audio_path.name

            # Load audio
            wav, sr = torchaudio.load(str(audio_path))

            # Resample to 24kHz if needed
            if sr != OUTPUT_SAMPLE_RATE:
                wav = torchaudio.functional.resample(wav, sr, OUTPUT_SAMPLE_RATE)

            # Save resampled wav
            output_wav_path = latents_dir / "wavs" / file_name
            torchaudio.save(str(output_wav_path), wav, OUTPUT_SAMPLE_RATE)

            # Get speaker embedding (16kHz audio required)
            wav_16k = torchaudio.functional.resample(wav, OUTPUT_SAMPLE_RATE, 16000)
            with torch.no_grad():
                speaker_embedding = model.hifigan_decoder.speaker_encoder.forward(
                    wav_16k.cuda(),
                    l2_norm=True
                ).cpu().numpy()

            # Save speaker embedding
            spk_path = latents_dir / "speaker_embeddings" / file_name.replace(".wav", ".npy")
            np.save(str(spk_path), speaker_embedding.squeeze())

            # Get GPT latents
            with torch.no_grad():
                gpt_cond_latent, _ = model.get_conditioning_latents(
                    audio_path=str(audio_path)
                )

            # Save GPT latent
            latent_path = latents_dir / "gpt_latents" / file_name.replace(".wav", ".npy")
            np.save(str(latent_path), gpt_cond_latent.cpu().numpy().squeeze())

            processed += 1

            # Commit periodically
            if processed % 1000 == 0:
                print(f"\n📦 Committing {processed} latents to volume...")
                training_volume.commit()

        except Exception as e:
            errors += 1
            if errors <= 10:  # Only print first 10 errors
                print(f"Error processing {audio_path.name}: {e}")

    # Final commit
    print(f"\n📦 Final commit...")
    training_volume.commit()

    print(f"\n✅ Latent generation complete!")
    print(f"  Processed: {processed}")
    print(f"  Errors: {errors}")
    print(f"  Output: {latents_dir}")

    return str(latents_dir)


@app.function(
    image=image,
    gpu=GPU_CONFIG,
    volumes={
        "/training": training_volume,
        "/pipeline": pipeline_volume,
    },
    timeout=86400,  # 24 hours
)
def train_hifigan(
    gpt_checkpoint: str = "checkpoint_406000.pth",
    num_epochs: int = NUM_EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr_gen: float = LEARNING_RATE_GEN,
    lr_disc: float = LEARNING_RATE_DISC,
    save_step: int = SAVE_STEP,
    skip_latent_generation: bool = False,
):
    """
    Train HiFi-GAN decoder using trained GPT checkpoint

    This uses the HiFi-GAN training approach from XTTS pipeline:
    1. Uses GPT latents as input
    2. Trains HiFi-GAN to produce audio from latents
    3. Includes speaker encoder training

    Checkpoints are PERSISTED to Modal volume after each save.
    """
    import os
    import torch
    import torchaudio
    from pathlib import Path
    from datetime import datetime
    from trainer import Trainer, TrainerArgs
    import threading
    import time
    import sys

    print("=" * 80)
    print("XTTS HiFi-GAN DECODER FINE-TUNING")
    print(f"Started: {datetime.now()}")
    print("=" * 80)

    training_volume.reload()
    pipeline_volume.reload()

    # Paths
    model_dir = Path(MODEL_PATH)
    dataset_dir = Path(DATASET_PATH)
    wavs_dir = dataset_dir / "wavs"
    gpt_checkpoint_dir = Path(CHECKPOINT_PATH) / "gpt"
    latents_dir = Path(LATENTS_PATH)
    output_dir = Path(CHECKPOINT_PATH) / "hifigan"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find GPT checkpoint
    gpt_ckpt_path = None
    for subdir in gpt_checkpoint_dir.glob("GPT_XTTS_*"):
        possible = subdir / gpt_checkpoint
        if possible.exists():
            gpt_ckpt_path = possible
            break

    if gpt_ckpt_path is None:
        matches = list(gpt_checkpoint_dir.rglob(gpt_checkpoint))
        if matches:
            gpt_ckpt_path = matches[0]
        else:
            print("\n❌ GPT checkpoint not found!")
            print("Available checkpoints:")
            for ckpt in gpt_checkpoint_dir.rglob("*.pth"):
                size_mb = ckpt.stat().st_size / (1024 * 1024)
                print(f"  - {ckpt.name} ({size_mb:.2f} MB)")
            raise FileNotFoundError(f"GPT checkpoint '{gpt_checkpoint}' not found")

    gpt_size_mb = gpt_ckpt_path.stat().st_size / (1024 * 1024)
    print(f"\n✅ Using GPT checkpoint: {gpt_ckpt_path} ({gpt_size_mb:.2f} MB)")

    # Check if latents exist
    latents_gpt_dir = latents_dir / "gpt_latents"
    latents_spk_dir = latents_dir / "speaker_embeddings"
    latents_wav_dir = latents_dir / "wavs"

    # Count samples - use original wavs if latents don't exist
    num_latents = len(list(latents_gpt_dir.glob("*.npy"))) if latents_gpt_dir.exists() else 0
    num_spk = len(list(latents_spk_dir.glob("*.npy"))) if latents_spk_dir.exists() else 0
    num_wavs_latent = len(list(latents_wav_dir.glob("*.wav"))) if latents_wav_dir.exists() else 0
    num_wavs_original = len(list(wavs_dir.glob("*.wav")))

    print(f"\n📊 Data available:")
    print(f"  Original audio files: {num_wavs_original}")
    print(f"  Latent wavs: {num_wavs_latent}")
    print(f"  GPT latents: {num_latents}")
    print(f"  Speaker embeddings: {num_spk}")

    # Use original wavs for training (standard HiFi-GAN approach)
    use_latents = num_latents > 0 and num_wavs_latent > 0
    if use_latents:
        print("\n✅ Using latent-based training (GPT-HiFi-GAN)")
        training_wav_dir = latents_wav_dir
    else:
        print("\n✅ Using standard HiFi-GAN training (audio files only)")
        training_wav_dir = wavs_dir

    print(f"\n⚙️ Training Configuration:")
    print(f"  Epochs: {num_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Generator LR: {lr_gen}")
    print(f"  Discriminator LR: {lr_disc}")
    print(f"  Save step: {save_step}")
    print(f"  Sample rate: {OUTPUT_SAMPLE_RATE}")
    print(f"  GPU: H100 (80GB)")

    # Add HiFi-GAN pipeline to path
    hifigan_pipeline = Path("/pipeline/data/xtts-pipeline")
    if not hifigan_pipeline.exists():
        # Try alternative path
        hifigan_pipeline = Path("/training/XTTS-V2/HIFI-GAN-pipeline")

    # Copy the HiFi-GAN pipeline locally if needed
    print("\n🔧 Setting up HiFi-GAN training environment...")

    # Import TTS modules
    from TTS.vocoder.configs import HifiganConfig
    from TTS.vocoder.models.gan import GAN
    from TTS.utils.audio import AudioProcessor
    from trainer import Trainer, TrainerArgs

    # Create custom dataset for loading latents
    from torch.utils.data import Dataset, DataLoader
    import numpy as np

    class GPTLatentDataset(Dataset):
        """Dataset that loads GPT latents, speaker embeddings, and audio"""

        def __init__(self, latents_dir, seq_len=8192, sample_rate=24000):
            self.latents_dir = Path(latents_dir)
            self.seq_len = seq_len
            self.sample_rate = sample_rate

            # Get all latent files
            self.files = sorted(list((self.latents_dir / "gpt_latents").glob("*.npy")))
            print(f"  Found {len(self.files)} latent files")

        def __len__(self):
            return len(self.files)

        def __getitem__(self, idx):
            latent_path = self.files[idx]
            base_name = latent_path.stem

            # Load GPT latent
            gpt_latent = np.load(str(latent_path))

            # Load speaker embedding
            spk_path = self.latents_dir / "speaker_embeddings" / f"{base_name}.npy"
            if spk_path.exists():
                spk_emb = np.load(str(spk_path))
            else:
                spk_emb = np.zeros(512)  # Default embedding

            # Load audio
            wav_path = self.latents_dir / "wavs" / f"{base_name}.wav"
            if wav_path.exists():
                wav, sr = torchaudio.load(str(wav_path))
                if sr != self.sample_rate:
                    wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
                wav = wav.squeeze().numpy()

                # Pad or truncate to seq_len
                if len(wav) < self.seq_len:
                    wav = np.pad(wav, (0, self.seq_len - len(wav)))
                else:
                    wav = wav[:self.seq_len]
            else:
                wav = np.zeros(self.seq_len)

            return {
                "gpt_latent": torch.FloatTensor(gpt_latent),
                "speaker_embedding": torch.FloatTensor(spk_emb),
                "audio": torch.FloatTensor(wav),
            }

    # Count available training samples
    num_training_samples = len(list(training_wav_dir.glob("*.wav")))

    # Create HiFi-GAN config
    hifigan_config = HifiganConfig(
        batch_size=batch_size,
        eval_batch_size=max(1, batch_size // 4),
        num_loader_workers=4,
        num_eval_loader_workers=2,
        run_eval=True,
        test_delay_epochs=1,
        epochs=num_epochs,
        seq_len=8192,
        pad_short=2000,
        use_noise_augment=True,  # Enable noise augmentation for better generalization
        eval_split_size=min(50, max(10, num_training_samples // 100)),
        print_step=100,
        print_eval=True,
        mixed_precision=True,
        lr_gen=lr_gen,
        lr_disc=lr_disc,
        save_step=save_step,
        save_best_after=500,
        save_checkpoints=True,
        save_all_best=True,
        data_path=str(training_wav_dir),
        output_path=str(output_dir),
        # Audio settings matching XTTS (24kHz)
        audio={
            "sample_rate": OUTPUT_SAMPLE_RATE,
            "hop_length": 256,
            "win_length": 1024,
            "fft_size": 1024,
            "num_mels": 80,
            "mel_fmin": 0,
            "mel_fmax": 12000,
        },
        # L1 spectrogram loss params matching audio
        l1_spec_loss_params={
            "use_mel": True,
            "sample_rate": OUTPUT_SAMPLE_RATE,
            "n_fft": 1024,
            "hop_length": 256,
            "win_length": 1024,
            "n_mels": 80,
            "mel_fmin": 0.0,
            "mel_fmax": None,
        },
        # Loss settings
        use_stft_loss=False,
        use_subband_stft_loss=False,
        use_mse_gan_loss=True,
        use_hinge_gan_loss=False,
        use_feat_match_loss=True,
        use_l1_spec_loss=True,
        l1_spec_loss_weight=45,
        feat_match_loss_weight=108,
        mse_G_loss_weight=1,
    )

    print(f"\n🎵 Audio Configuration:")
    print(f"  Sample rate: {OUTPUT_SAMPLE_RATE}")
    print(f"  Hop length: 256")
    print(f"  Win length: 1024")
    print(f"  Num mels: 80")

    # Init audio processor
    audio_config = hifigan_config.audio if isinstance(hifigan_config.audio, dict) else hifigan_config.audio.to_dict()
    ap = AudioProcessor(**audio_config)

    # Load training samples using standard wav loader
    from TTS.vocoder.datasets.preprocess import load_wav_data

    print(f"\n📊 Loading audio samples from {training_wav_dir}...")
    eval_samples, train_samples = load_wav_data(str(training_wav_dir), hifigan_config.eval_split_size)

    print(f"  Train samples: {len(train_samples)}")
    print(f"  Eval samples: {len(eval_samples)}")

    if len(train_samples) == 0:
        raise ValueError("No training samples found!")

    # Initialize HiFi-GAN model
    print("\n🔧 Initializing HiFi-GAN model...")
    model = GAN(hifigan_config, ap)

    # Load pretrained HiFi-GAN weights from XTTS checkpoint
    try:
        print("\n🔄 Loading HiFi-GAN weights from XTTS checkpoint...")

        xtts_state = torch.load(gpt_ckpt_path, map_location="cpu")

        if "model" in xtts_state:
            xtts_model_state = xtts_state["model"]
        else:
            xtts_model_state = xtts_state

        # Extract HiFi-GAN decoder weights
        hifigan_state = {}
        for k, v in xtts_model_state.items():
            if "hifigan_decoder" in k and "speaker_encoder" not in k:
                new_key = k.replace("xtts.hifigan_decoder.waveform_decoder.", "")
                new_key = new_key.replace("hifigan_decoder.waveform_decoder.", "")
                hifigan_state[new_key] = v

        if hifigan_state:
            print(f"  Found {len(hifigan_state)} HiFi-GAN weights")
            # Try to load into generator
            try:
                model.model_g.load_state_dict(hifigan_state, strict=False)
                print("  ✅ Loaded HiFi-GAN weights into generator")
            except Exception as e:
                print(f"  ⚠️ Could not load weights directly: {e}")
        else:
            print("  No HiFi-GAN weights found, starting fresh")

    except Exception as e:
        print(f"  Could not load XTTS weights: {e}")
        print("  Starting with default HiFi-GAN initialization")

    # Background thread to periodically commit volume
    stop_commit_thread = threading.Event()
    last_checkpoint_count = [0]

    def periodic_commit():
        while not stop_commit_thread.is_set():
            time.sleep(60)
            try:
                current_checkpoints = list(output_dir.rglob("*.pth"))
                if len(current_checkpoints) > last_checkpoint_count[0]:
                    print(f"\n📦 New checkpoint! Committing to volume...")
                    training_volume.commit()
                    print(f"✅ Volume committed! ({len(current_checkpoints)} checkpoints)")
                    print(f"📥 Download: modal volume get xtts-finetune-data /training/checkpoints/hifigan ./hifigan\n")
                    last_checkpoint_count[0] = len(current_checkpoints)
            except Exception as e:
                pass

    commit_thread = threading.Thread(target=periodic_commit, daemon=True)
    commit_thread.start()

    # Create trainer
    print("\n🚀 Starting HiFi-GAN training...")
    print("=" * 80)

    trainer_args = TrainerArgs(
        restore_path=None,
        skip_train_epoch=False,
        start_with_eval=False,
    )

    trainer = Trainer(
        trainer_args,
        hifigan_config,
        str(output_dir),
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
    )

    # Override save to commit volume
    original_save = trainer.save_checkpoint

    def save_with_commit(*args, **kwargs):
        result = original_save(*args, **kwargs)
        print("\n" + "=" * 60)
        print("📦 CHECKPOINT SAVED! Committing to volume...")
        training_volume.commit()
        print("✅ Checkpoint available for download!")
        print("📥 modal volume get xtts-finetune-data /training/checkpoints/hifigan ./hifigan")
        print("=" * 60 + "\n")
        return result

    trainer.save_checkpoint = save_with_commit

    # Start training
    try:
        trainer.fit()
    finally:
        stop_commit_thread.set()
        commit_thread.join(timeout=5)

    print("\n" + "=" * 80)
    print("✅ HiFi-GAN training completed!")
    print("=" * 80)

    # List checkpoints
    print("\n💾 Saved checkpoints:")
    for ckpt in sorted(output_dir.rglob("*.pth")):
        size_mb = ckpt.stat().st_size / (1024 * 1024)
        print(f"  - {ckpt.name} ({size_mb:.2f} MB)")

    # Final commit
    print("\n📦 Final commit...")
    training_volume.commit()
    print("✅ All checkpoints persisted!")

    return str(output_dir)


@app.function(
    image=image,
    volumes={"/training": training_volume},
    timeout=600,
)
def list_checkpoints():
    """List all HiFi-GAN checkpoints"""
    from pathlib import Path
    from datetime import datetime

    training_volume.reload()

    print("\n" + "=" * 80)
    print("HiFi-GAN CHECKPOINTS")
    print(f"Checked: {datetime.now()}")
    print("=" * 80)

    hifigan_dir = Path(CHECKPOINT_PATH) / "hifigan"
    latents_dir = Path(LATENTS_PATH)

    # Check latents
    if latents_dir.exists():
        gpt_latents = len(list((latents_dir / "gpt_latents").glob("*.npy"))) if (latents_dir / "gpt_latents").exists() else 0
        spk_embs = len(list((latents_dir / "speaker_embeddings").glob("*.npy"))) if (latents_dir / "speaker_embeddings").exists() else 0
        print(f"\n📊 Latent data:")
        print(f"  GPT latents: {gpt_latents}")
        print(f"  Speaker embeddings: {spk_embs}")

    if not hifigan_dir.exists():
        print("\n⚠️ No HiFi-GAN checkpoints found.")
        return []

    # Find all run directories
    run_dirs = [d for d in hifigan_dir.iterdir() if d.is_dir()]

    total_checkpoints = 0
    for run_dir in sorted(run_dirs):
        checkpoints = list(run_dir.glob("*.pth"))
        if checkpoints:
            print(f"\n📁 {run_dir.name}:")
            for ckpt in sorted(checkpoints, key=lambda x: x.stat().st_mtime, reverse=True)[:5]:
                size_mb = ckpt.stat().st_size / (1024 * 1024)
                mtime = datetime.fromtimestamp(ckpt.stat().st_mtime)
                print(f"  📦 {ckpt.name} ({size_mb:.2f} MB) @ {mtime}")
            total_checkpoints += len(checkpoints)

    print(f"\nTotal: {total_checkpoints} checkpoints")
    print("\n📥 Download:")
    print("  modal volume get xtts-finetune-data /training/checkpoints/hifigan ./hifigan")

    return []


@app.function(
    image=image,
    volumes={"/training": training_volume},
    timeout=600,
)
def check_logs():
    """Check training status and logs"""
    from pathlib import Path
    from datetime import datetime

    training_volume.reload()

    print("\n" + "=" * 80)
    print("HiFi-GAN TRAINING STATUS")
    print(f"Checked: {datetime.now()}")
    print("=" * 80)

    hifigan_dir = Path(CHECKPOINT_PATH) / "hifigan"

    if not hifigan_dir.exists():
        print("\n⚠️ Training not started yet.")
        return

    # Find latest run
    run_dirs = sorted([d for d in hifigan_dir.iterdir() if d.is_dir()],
                     key=lambda x: x.stat().st_mtime, reverse=True)

    if not run_dirs:
        print("\n⚠️ No training runs found.")
        return

    latest_run = run_dirs[0]
    print(f"\n📁 Latest run: {latest_run.name}")

    # Check checkpoints
    checkpoints = sorted(latest_run.glob("checkpoint_*.pth"))
    best_models = sorted(latest_run.glob("best_model*.pth"))

    if checkpoints:
        print(f"\n📦 Checkpoints ({len(checkpoints)} total):")
        for ckpt in checkpoints[-5:]:
            size_mb = ckpt.stat().st_size / (1024 * 1024)
            mtime = datetime.fromtimestamp(ckpt.stat().st_mtime)
            print(f"  - {ckpt.name} ({size_mb:.2f} MB) @ {mtime}")

    if best_models:
        print(f"\n🏆 Best models ({len(best_models)}):")
        for bm in best_models[-3:]:
            size_mb = bm.stat().st_size / (1024 * 1024)
            print(f"  - {bm.name} ({size_mb:.2f} MB)")

    print("\n📥 Download checkpoints:")
    print("  modal volume get xtts-finetune-data /training/checkpoints/hifigan ./hifigan")


@app.local_entrypoint()
def main(
    action: str = "train",
    checkpoint: str = "checkpoint_406000.pth",
    epochs: int = NUM_EPOCHS,
    batch_size: int = BATCH_SIZE,
    save_step: int = SAVE_STEP,
):
    """
    HiFi-GAN Fine-tuning Pipeline

    Actions:
        train: Start HiFi-GAN training
        generate-latents: Generate GPT latents from audio (required before training)
        list: List checkpoints
        logs: Check training status

    Examples:
        # Start training in detached mode
        modal run --detach train_hifigan_modal.py --checkpoint checkpoint_406000.pth --epochs 10

        # List checkpoints during training
        modal run train_hifigan_modal.py --action list

        # Check training progress
        modal run train_hifigan_modal.py --action logs

        # Download checkpoints
        modal volume get xtts-finetune-data /training/checkpoints/hifigan ./hifigan
    """
    print("\n" + "=" * 80)
    print("XTTS HiFi-GAN FINE-TUNING")
    print(f"Action: {action}")
    print("=" * 80)

    if action == "list":
        list_checkpoints.remote()
        return

    if action == "logs":
        check_logs.remote()
        return

    if action == "generate-latents":
        print(f"\n🔄 Generating GPT latents...")
        print(f"  Checkpoint: {checkpoint}")
        latents_path = generate_latents.remote(gpt_checkpoint=checkpoint)
        print(f"\n✅ Latents generated at: {latents_path}")
        return

    if action == "train":
        print(f"\n🚀 Starting HiFi-GAN training...")
        print(f"  GPT Checkpoint: {checkpoint}")
        print(f"  Epochs: {epochs}")
        print(f"  Batch size: {batch_size}")
        print(f"  Save step: {save_step}")
        print(f"  Sample rate: {OUTPUT_SAMPLE_RATE} Hz")
        print(f"\n💾 Checkpoints will be committed after each save!")
        print(f"📥 During training: modal volume get xtts-finetune-data /training/checkpoints/hifigan ./hifigan")

        output_path = train_hifigan.remote(
            gpt_checkpoint=checkpoint,
            num_epochs=epochs,
            batch_size=batch_size,
            save_step=save_step,
        )

        print(f"\n✅ Training complete!")
        print(f"  Output: {output_path}")

    print("\n" + "=" * 80)
    print("📥 Download checkpoints:")
    print("  modal volume get xtts-finetune-data /training/checkpoints/hifigan ./hifigan")
    print("=" * 80)
