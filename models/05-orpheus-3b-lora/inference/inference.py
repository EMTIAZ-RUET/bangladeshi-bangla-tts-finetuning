"""
Orpheus 3B — Bangla TTS (High Data Fine-tuning)
Model: EMTIAZZ/bangladeshi-bangla-tts-orpheus-3b-high-data

Quick start:
    pip install torch torchaudio transformers peft snac soundfile huggingface_hub
    python3 inference.py

Note: The base model (canopylabs/orpheus-3b-0.1-pretrained) is gated.
      Request access at: https://huggingface.co/canopylabs/orpheus-3b-0.1-pretrained
      Then set your HF token below or via: huggingface-cli login
"""

import torch
import soundfile as sf
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from snac import SNAC

# ── Settings ───────────────────────────────────────────────────────────────────
BASE_MODEL   = "canopylabs/orpheus-3b-0.1-pretrained"
LORA_ADAPTER = "EMTIAZZ/bangladeshi-bangla-tts-orpheus-3b-high-data"
HF_TOKEN     = None   # Set your token here if needed, e.g. "hf_..."

# ── Special tokens (Orpheus format — do not change) ───────────────────────────
TOKENISER_LENGTH = 128256
END_OF_TEXT      = 128009
START_OF_SPEECH  = TOKENISER_LENGTH + 1   # 128257
END_OF_SPEECH    = TOKENISER_LENGTH + 2   # 128258
START_OF_HUMAN   = TOKENISER_LENGTH + 3   # 128259
END_OF_HUMAN     = TOKENISER_LENGTH + 4   # 128260
PAD_TOKEN        = TOKENISER_LENGTH + 7   # 128263

# ── Device selection ──────────────────────────────────────────────────────────
device = (
    torch.device("cuda")  if torch.cuda.is_available()         else
    torch.device("mps")   if torch.backends.mps.is_available() else
    torch.device("cpu")
)
print(f"Using device: {device}")

# ── Load model ────────────────────────────────────────────────────────────────
print("Loading base model (this takes ~30s)...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, token=HF_TOKEN)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    dtype=torch.float16,
    low_cpu_mem_usage=True,
    token=HF_TOKEN,
)
model = model.to(device)

# Resize embeddings to match fine-tuning vocab (156940 vs base 156939)
model.resize_token_embeddings(156940)

print("Loading LoRA adapter from HuggingFace...")
model = PeftModel.from_pretrained(model, LORA_ADAPTER, token=HF_TOKEN)
model.eval()

snac_device = "cuda" if torch.cuda.is_available() else "cpu"
snac_model  = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to(snac_device)
print("Model ready!\n")


# ── Inference function ────────────────────────────────────────────────────────
def generate(text: str, output_path: str = "output.wav",
             temperature: float = 0.6, max_new_tokens: int = 1500):
    """Convert Bangla text to speech and save as WAV."""
    input_ids = tokenizer(text, return_tensors="pt").input_ids
    ids = torch.cat([
        torch.tensor([[START_OF_HUMAN]]),
        input_ids,
        torch.tensor([[END_OF_TEXT, END_OF_HUMAN]])
    ], dim=1)

    with torch.no_grad():
        out = model.generate(
            ids.to(device),
            attention_mask=torch.ones_like(ids).to(device),
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            repetition_penalty=1.1,
            eos_token_id=END_OF_SPEECH,
            pad_token_id=PAD_TOKEN,
        )

    # Extract audio codes after START_OF_SPEECH token
    idx = (out == START_OF_SPEECH).nonzero(as_tuple=True)
    cropped = out[:, idx[1][-1].item()+1:] if len(idx[1]) > 0 else out
    row = cropped[0][cropped[0] != END_OF_SPEECH]
    row = row[:(len(row)//7)*7]
    codes = [t.item()-128266 for t in row]

    if len(codes) < 7:
        print("Warning: not enough audio codes generated.")
        return None

    # Reconstruct 3-layer SNAC codes from 7-code interleaving
    l1, l2, l3 = [], [], []
    for j in range(len(codes)//7):
        l1.append(codes[7*j])
        l2.append(codes[7*j+1]-4096)
        l3.append(codes[7*j+2]-8192);  l3.append(codes[7*j+3]-12288)
        l2.append(codes[7*j+4]-16384)
        l3.append(codes[7*j+5]-20480); l3.append(codes[7*j+6]-24576)

    audio = snac_model.decode([
        torch.tensor(l1).unsqueeze(0).to(snac_device),
        torch.tensor(l2).unsqueeze(0).to(snac_device),
        torch.tensor(l3).unsqueeze(0).to(snac_device),
    ])
    audio_np = audio.detach().squeeze().cpu().numpy()
    sf.write(output_path, audio_np, samplerate=24000)
    print(f"Saved: {output_path}  ({len(audio_np)/24000:.2f}s)")
    return output_path


# ── Run demo ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    samples = [
        ("আজকে আমার জীবনের সবচেয়ে সুন্দর দিন! আমি এত খুশি যে কথায় প্রকাশ করতে পারছি না!", "output_1_happy.wav"),
        ("শান্ত থাকুন, সবকিছু ঠিক হয়ে যাবে। ধৈর্য ধরে এগিয়ে যান।",                        "output_2_calm.wav"),
    ]
    for text, fname in samples:
        print(f"Generating: {text[:50]}")
        generate(text, fname)
