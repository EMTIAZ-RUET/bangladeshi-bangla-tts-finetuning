#!/usr/bin/env python3
"""
Test a fine-tuned Bangla Kokoro model.
======================================
Bangla is NOT a native Kokoro/misaki language, so we cannot use KPipeline's
built-in G2P. Instead we phonemize with misaki's espeak Bangla G2P (identical to
training) and feed phonemes straight into KModel, indexing the voicepack by
phoneme length exactly as KPipeline does internally (pack[len(ps)-1]).

Usage:
    # From a Stage-2 training checkpoint (auto-converts to KModel format):
    python scripts/test_inference_bangla.py \
        --checkpoint StyleTTS2/logs/kokoro-bangla/epoch_2nd_00009.pth \
        --voicepack voices/bn_speaker0.pt \
        --config training/config.json \
        --output-dir test_output/ --speed 1.0

    # speed < 1.0  => slower / clearer articulation (same lever we used before)
"""
import argparse, sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[1]
# prefer the kokoro submodule that setup_pod.sh checked out under the kikiri clone
for cand in (_repo_root / "kokoro", _repo_root.parent / "kikiri-tts" / "kokoro"):
    if cand.exists():
        sys.path.insert(0, str(cand)); break
sys.path.insert(0, str(_repo_root))
from kokoro_symbols import dicts as KOKORO_VOCAB
VOCAB = set(KOKORO_VOCAB.keys())

TEST_SENTENCES = [
    "আমি বাংলায় কথা বলি এবং বাংলা আমার মাতৃভাষা।",
    "আপনাকে স্বাগতম, আমরা আপনাকে সাহায্য করতে সবসময় প্রস্তুত আছি।",
    "আজকের আবহাওয়া খুব সুন্দর, চলুন বাইরে ঘুরতে যাই।",
    "বাংলাদেশের রাজধানী ঢাকা একটি ব্যস্ত ও প্রাণবন্ত শহর।",
    "শিক্ষা জাতির মেরুদণ্ড, তাই আমাদের পড়াশোনায় মনোযোগী হতে হবে।",
]


def convert_checkpoint(checkpoint_path: str, output_path: str) -> str:
    """Stage-2 StyleTTS2 checkpoint -> KModel format (5 inference components, module. prefix)."""
    import torch
    print(f"converting checkpoint: {checkpoint_path}")
    net = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["net"]
    def with_prefix(sd):
        return {("module." + k if not k.startswith("module.") else k): v for k, v in sd.items()}
    weights = {}
    for key in ["bert", "bert_encoder", "predictor", "text_encoder", "decoder"]:
        if key in net:
            weights[key] = with_prefix(net[key]); print(f"  {key}: {len(weights[key])} keys")
        else:
            print(f"  WARNING: '{key}' missing")
    out = Path(output_path); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(weights, str(out))
    print(f"  saved KModel weights: {out} ({out.stat().st_size/1e6:.1f} MB)")
    return str(out)


def run(model_path, voicepack_path, config_path, output_dir, device, speed):
    import torch, soundfile as sf
    from kokoro import KModel
    from bangla_g2p import get_bangla_g2p

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}  speed: {speed}")

    kmodel = KModel(repo_id="hexgrad/Kokoro-82M", config=config_path, model=model_path).to(device).eval()
    voice = torch.load(voicepack_path, map_location="cpu", weights_only=True)  # [510,1,256]
    g2p = get_bangla_g2p()
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)

    for i, text in enumerate(TEST_SENTENCES):
        ps = g2p(text)
        ps = "".join(c for c in ps if c in VOCAB)          # keep Kokoro vocab, keep len aligned to voice index
        if len(ps) > 510:
            ps = ps[:510]
        ref_s = voice[len(ps) - 1]                          # [1,256] — same indexing KPipeline uses
        with torch.no_grad():
            audio = kmodel(ps, ref_s, speed=speed)
        audio = audio.detach().cpu().numpy() if hasattr(audio, "detach") else audio
        p = out / f"bangla_{i+1:02d}.wav"
        sf.write(str(p), audio, 24000)
        print(f"[{i+1}] {text[:38]}...  ps[:40]={ps[:40]!r}  -> {p} ({len(audio)/24000:.1f}s)")
    print(f"\ndone -> {output_dir}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint", help="StyleTTS2 Stage-2 checkpoint (.pth) — auto-converted")
    g.add_argument("--model", help="already-converted KModel weights (.pth)")
    ap.add_argument("--voicepack", required=True, help="voicepack .pt from extract_voicepack.py")
    ap.add_argument("--config", default="training/config.json", help="Kokoro config.json (from convert_weights.py)")
    ap.add_argument("--output-dir", default="test_output/")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--speed", type=float, default=1.0, help="<1.0 = slower/clearer, >1.0 = faster")
    args = ap.parse_args()

    model_path = (convert_checkpoint(args.checkpoint, str(Path(args.output_dir) / "kokoro_bangla_converted.pth"))
                  if args.checkpoint else args.model)
    run(model_path, args.voicepack, args.config, args.output_dir, args.device, args.speed)


if __name__ == "__main__":
    main()
