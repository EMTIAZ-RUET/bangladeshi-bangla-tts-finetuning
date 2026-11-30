"""
Bangladeshi Bangla TTS — VITS Model
Model: EMTIAZZ/bangladeshi-bangla-tts-vits

Quick start:
    pip install torch torchaudio TTS==0.22.0 soundfile huggingface_hub "bangla==0.0.2"
    python3 inference.py

Note: bangla==0.0.2 is required for Python < 3.10 compatibility.
"""

from huggingface_hub import hf_hub_download
from TTS.utils.synthesizer import Synthesizer

REPO_ID = "EMTIAZZ/bangladeshi-bangla-tts-vits"

# ── Download model files from HuggingFace ────────────────────────────────────
print("Downloading model from HuggingFace...")
model_path  = hf_hub_download(REPO_ID, "pytorch_model.pth")
config_path = hf_hub_download(REPO_ID, "config.json")
print("Download complete.\n")

# ── Load model ────────────────────────────────────────────────────────────────
print("Loading VITS model...")
synthesizer = Synthesizer(
    tts_checkpoint=model_path,
    tts_config_path=config_path,
    use_cuda=False,
)
print("Model ready!\n")


# ── Inference function ────────────────────────────────────────────────────────
def generate(text: str, output_path: str = "output.wav"):
    """Convert Bangla text to speech and save as WAV."""
    print(f"Generating: {text}")
    wav = synthesizer.tts(text)
    synthesizer.save_wav(wav, output_path)
    print(f"Saved: {output_path}\n")
    return output_path


# ── Run demo ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    samples = [
        ("আজকে আমার জীবনের সবচেয়ে সুন্দর দিন!",  "output_1_happy.wav"),
        ("শান্ত থাকুন, সবকিছু ঠিক হয়ে যাবে।",     "output_2_calm.wav"),
    ]
    for text, fname in samples:
        generate(text, fname)
