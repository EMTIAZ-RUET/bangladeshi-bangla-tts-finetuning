"""
Modal training script — Chatterbox Bengali finetuning
Run with:   python3 -m modal run --detach train_modal.py
Monitor:    python3 -m modal app logs <app-id>
"""

import json
import os
import modal

# ─── App ──────────────────────────────────────────────────────────────────────
app = modal.App("chatterbox-bangla-finetune")

# ─── Volume (your Bangla dataset lives here) ───────────────────────────────────
vol = modal.Volume.from_name("new-finetune-data")
vol_out = modal.Volume.from_name("chatterbox-v2-output", create_if_missing=True)

# Paths inside the volume (mounted at /data)
VOLUME_MOUNT = "/data"
OUTPUT_MOUNT = "/output"
CSV_PATH     = f"{VOLUME_MOUNT}/dataset/metadata_train.csv"
WAV_DIR      = f"{VOLUME_MOUNT}/dataset/wavs"
PREPROCESSED = f"{VOLUME_MOUNT}/preprocessed"
OUTPUT_DIR   = OUTPUT_MOUNT

# ─── Ignore helper ─────────────────────────────────────────────────────────────
_EXCLUDE = {
    "pretrained_models", "__pycache__", ".git",
    "MyTTSDataset", "chatterbox_output",
    "bangla_test1.wav", "bangla_test2.wav",
}

def _ignore(p):
    """Return True if the path should be excluded from the container mount."""
    parts = p.parts
    return bool(parts and parts[0] in _EXCLUDE)

# ─── Container image ───────────────────────────────────────────────────────────
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(["git", "ffmpeg", "libsndfile1", "libgomp1"])
    # PyTorch with CUDA 12.4
    .pip_install(
        "torch==2.6.0",
        "torchaudio==2.6.0",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    # Install chatterbox-tts first so it can pin its own transformers version
    .pip_install(
        "chatterbox-tts==0.1.2",
        "silero-vad==6.2.0",
        "librosa==0.11.0",
        "soundfile==0.13.1",
        "omegaconf",
        "pyloudnorm",
        "pandas",
        "tqdm",
        "tensorboard",
        "requests",
        "huggingface_hub",
        "hf_transfer",
        "num2words",
    )
    # Training extras — no conflicting transformers pin
    .pip_install(
        "accelerate",
        "peft==0.17.1",
        "safetensors",
    )
    # Bengali text-processing packages
    .pip_install(
        "bangla",
        "bnnumerizer",
        "bnunicodenormalizer",
    )
    # Mount local project into /workspace at container start-up
    .add_local_dir(".", remote_path="/workspace", ignore=_ignore)
)

# ─── Training function ─────────────────────────────────────────────────────────
@app.function(
    image=image,
    gpu="H100",           # 80 GB — faster training, larger batch
    volumes={VOLUME_MOUNT: vol, OUTPUT_MOUNT: vol_out},
    timeout=86400,        # 24-hour max (Modal hard limit)
)
def finetune():
    import sys
    import subprocess

    os.chdir("/workspace")
    sys.path.insert(0, "/workspace")  # make `src` importable
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    SEP = "=" * 60

    # ── STEP 1: Download pretrained Chatterbox weights ──────────────────────
    print(f"\n{SEP}\nSTEP 1 — Downloading pretrained models\n{SEP}")
    r = subprocess.run([sys.executable, "setup.py"],
                       capture_output=True, text=True, check=True)
    print(r.stdout)
    if r.stderr:
        print("[stderr]", r.stderr[-2000:])

    # ── STEP 2: Merge Bengali tokens into tokenizer ─────────────────────────
    print(f"\n{SEP}\nSTEP 2 — Merging Bengali tokens\n{SEP}")
    r = subprocess.run([sys.executable, "add_bangla_tokens.py"],
                       capture_output=True, text=True, check=True)
    print(r.stdout)
    if r.stderr:
        print("[stderr]", r.stderr[-2000:])

    # Read final vocab size from the updated tokenizer
    with open("/workspace/pretrained_models/tokenizer.json", encoding="utf-8") as f:
        new_vocab_size = len(json.load(f)["model"]["vocab"])
    print(f"\nFinal vocab size: {new_vocab_size}")

    # ── STEP 3: Patch TrainConfig for Modal paths ───────────────────────────
    print(f"\n{SEP}\nSTEP 3 — Configuring training\n{SEP}")

    from src.config import TrainConfig

    # Skip preprocessing if enough .pt files already exist in the volume
    existing_pt = (
        sum(1 for f in os.listdir(PREPROCESSED) if f.endswith(".pt"))
        if os.path.isdir(PREPROCESSED) else 0
    )
    do_preprocess = existing_pt <= 1000

    # Build a dict of all overrides (both annotated fields and plain class vars)
    _overrides = {
        # Paths
        "model_dir":              "/workspace/pretrained_models",
        "csv_path":               CSV_PATH,
        "wav_dir":                WAV_DIR,
        "preprocessed_dir":       PREPROCESSED,
        "output_dir":             OUTPUT_DIR,
        # Mode flags (plain class vars — not dataclass fields)
        "ljspeech":               True,
        "json_format":            False,
        "preprocess":             do_preprocess,
        "is_turbo":               False,
        "is_inference":           False,
        # Hyperparameters
        "new_vocab_size":         new_vocab_size,
        "batch_size":             24,
        "grad_accum":             1,
        "num_epochs":             50,
        "learning_rate":          5e-6,
        "save_steps":             2000,
        "save_total_limit":       3,
        "dataloader_num_workers": 4,
        "max_text_len":           256,
        "max_speech_len":         850,
        "prompt_duration":        3.0,
    }

    # Monkeypatch __init__ so that train.py's `cfg = TrainConfig()` gets our values.
    # Python dataclass __init__ bakes defaults at class-definition time, so we must
    # override on the *instance* after the original __init__ runs.
    _orig_tc_init = TrainConfig.__init__
    def _patched_tc_init(self):
        _orig_tc_init(self)
        for k, v in _overrides.items():
            setattr(self, k, v)
    TrainConfig.__init__ = _patched_tc_init

    print(
        f"Preprocessing: {'SKIP' if not do_preprocess else 'RUN'} "
        f"({existing_pt} .pt files found)"
    )
    print(f"  csv_path  → {CSV_PATH}")
    print(f"  wav_dir   → {WAV_DIR}")
    print(f"  preproc   → {PREPROCESSED}")
    print(f"  output    → {OUTPUT_DIR}")
    print(f"  vocab     → {new_vocab_size}")
    print(f"  batch=24  grad_accum=1  epochs=50  lr=5e-6  (H100 resume from checkpoint)")

    # ── STEP 4: Run training ─────────────────────────────────────────────────
    print(f"\n{SEP}\nSTEP 4 — Training\n{SEP}")
    # Commit the volume now so preprocessed .pt files are durable before training
    # starts. If training times out, we can resume on the next run without re-preprocessing.
    print("  Committing volumes (preserving preprocessed files)...")
    vol.commit()
    vol_out.commit()

    from train import main as train_main
    train_main()

    # ── STEP 5: Commit volume writes ─────────────────────────────────────────
    print(f"\n{SEP}\nSTEP 5 — Committing volume\n{SEP}")
    vol.commit()
    vol_out.commit()
    print(f"Done. Model saved to  {OUTPUT_DIR}/t3_finetuned.safetensors")


# ─── Local entry point ─────────────────────────────────────────────────────────
@app.local_entrypoint()
def main():
    finetune.remote()
