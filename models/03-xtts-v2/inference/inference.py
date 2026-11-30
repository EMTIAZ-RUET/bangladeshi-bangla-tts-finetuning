#!/usr/bin/env python3
"""
XTTS v2 Bangla TTS — Inference script for EMTIAZZ/bangladeshi-bangla-tts-xtts-v2

Requirements:
    pip install "TTS==0.22.0" "transformers==4.36.0" "tokenizers==0.15.0" soundfile

Usage:
    python inference.py
    python inference.py --text "আপনার বাংলা টেক্সট এখানে" --output output.wav
    python inference.py --text "Hello world" --ref_audio my_speaker.wav --output output.wav
"""

import argparse
import os
import torch
import soundfile as sf
from huggingface_hub import snapshot_download
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts

REPO_ID = "EMTIAZZ/bangladeshi-bangla-tts-xtts-v2"

# Production inference parameters (matches Modal bangla-tts-production endpoint)
INFERENCE_PARAMS = dict(
    temperature=0.1,
    length_penalty=1.0,
    repetition_penalty=10.0,
    top_k=10,
    top_p=0.3,
)


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    # XTTS has MPS issues on Apple Silicon, fall back to CPU
    return "cpu"


def load_model(model_dir, device="cpu"):
    checkpoint_path = os.path.join(model_dir, "model.pth")
    config_path = os.path.join(model_dir, "config.json")
    vocab_path = os.path.join(model_dir, "vocab.json")

    print(f"Loading config from: {config_path}")
    config = XttsConfig()
    config.load_json(config_path)
    print(f"  Vocabulary size: {config.model_args.gpt_number_text_tokens} tokens")

    print("Initializing model...")
    model = Xtts.init_from_config(config)

    print(f"Loading checkpoint: {checkpoint_path}")
    model.load_checkpoint(
        config,
        checkpoint_dir=model_dir,
        checkpoint_path=checkpoint_path,
        vocab_path=vocab_path,
        use_deepspeed=False,
        eval=True,
    )

    print(f"Moving model to: {device}")
    model.to(device)
    model.eval()
    return model, config


def generate_speech(model, config, text, ref_audio_path, output_path):
    print(f"Computing speaker conditioning from: {ref_audio_path}")
    gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
        audio_path=ref_audio_path,
        gpt_cond_len=config.gpt_cond_len,
        max_ref_length=config.max_ref_len,
        sound_norm_refs=config.sound_norm_refs,
    )

    preview = text[:80] + ("..." if len(text) > 80 else "")
    print(f"Generating speech for: '{preview}'")

    # IMPORTANT: Use language="en" — the model was fine-tuned with this language code
    # to bypass XTTS tokenizer's language-specific preprocessing.
    # Using "bn" would produce wrong token encoding and garbled audio.
    output = model.inference(
        text=text,
        language="en",
        gpt_cond_latent=gpt_cond_latent,
        speaker_embedding=speaker_embedding,
        **INFERENCE_PARAMS,
    )

    wav = output["wav"]
    sf.write(output_path, wav, 24000)
    duration = len(wav) / 24000
    print(f"Saved: {output_path}  ({duration:.2f}s, 24kHz)")
    return wav


def main():
    parser = argparse.ArgumentParser(description="XTTS v2 Bangla TTS inference")
    parser.add_argument(
        "--text",
        type=str,
        default="আমি বাংলায় কথা বলতে পারি। এটি একটি পরীক্ষামূলক বাক্য।",
        help="Text to synthesize (Bangla or English)",
    )
    parser.add_argument(
        "--ref_audio",
        type=str,
        default=None,
        help="Reference speaker WAV file (default: bundled reference_audio.wav)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output.wav",
        help="Output WAV file path (default: output.wav)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device: cuda / cpu (default: auto-detect)",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default=None,
        help="Local model directory (default: downloads from HuggingFace)",
    )
    args = parser.parse_args()

    # Download model if not cached locally
    if args.model_dir:
        model_dir = args.model_dir
    else:
        print(f"Downloading model from HuggingFace: {REPO_ID}")
        model_dir = snapshot_download(REPO_ID)
        print(f"Model cached at: {model_dir}")

    ref_audio = args.ref_audio or os.path.join(model_dir, "reference_audio.wav")

    for label, path in [
        ("Config", os.path.join(model_dir, "config.json")),
        ("Vocab", os.path.join(model_dir, "vocab.json")),
        ("Checkpoint", os.path.join(model_dir, "model.pth")),
        ("Reference audio", ref_audio),
    ]:
        if not os.path.exists(path):
            print(f"ERROR: {label} not found at: {path}")
            return

    device = args.device or get_device()
    print(f"Using device: {device}")

    model, config = load_model(model_dir, device=device)
    generate_speech(model, config, args.text, ref_audio, args.output)
    print("Done!")


if __name__ == "__main__":
    main()
