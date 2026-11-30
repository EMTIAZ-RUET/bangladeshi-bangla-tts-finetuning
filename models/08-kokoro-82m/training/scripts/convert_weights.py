#!/usr/bin/env python3
"""
Convert Kokoro-82M weights -> StyleTTS2-trainable checkpoint.
=============================================================
Kokoro ships weights as   {'bert': {'module.k': t}, 'predictor': {...}, ...}
StyleTTS2 load wants       {'net': {'bert': sd, 'predictor': sd, ...}}

We strip the 'module.' prefix and wrap under 'net'. Components NOT present in
Kokoro (diffusion network, SLM discriminator) are simply absent — the training
config sets `load_only_params: true` so StyleTTS2 loads with strict=False and
those modules start fresh. (Kokoro has no diffusion; diff is disabled in config.)

Output: <out-dir>/kokoro_base.pth  and  <out-dir>/config.json (Kokoro's, for vocab).

Usage:
    python scripts/convert_weights.py --out-dir ./training
    python scripts/convert_weights.py --out-dir ./training --local kokoro-v1_0.pth
"""
import argparse, shutil, sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="./training")
    ap.add_argument("--local", default=None, help="use a local kokoro-v1_0.pth instead of downloading")
    ap.add_argument("--config", default=None, help="local config.json (else downloaded)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    import torch
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    dst = out / "kokoro_base.pth"
    if dst.exists() and not args.force:
        print(f"exists: {dst} (use --force to regenerate)"); return

    if args.local:
        model_path, config_path = args.local, args.config
    else:
        from huggingface_hub import hf_hub_download
        print("downloading hexgrad/Kokoro-82M ...")
        model_path = hf_hub_download("hexgrad/Kokoro-82M", "kokoro-v1_0.pth")
        config_path = hf_hub_download("hexgrad/Kokoro-82M", "config.json")

    print(f"loading {model_path}")
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    net, total = {}, 0
    for comp, sd in state.items():
        cleaned = {k.removeprefix("module."): v for k, v in sd.items()}
        total += sum(v.numel() for v in cleaned.values())
        net[comp] = cleaned
        print(f"  {comp}: {len(cleaned)} tensors")
    torch.save({"net": net}, dst)
    if config_path:
        shutil.copy2(config_path, out / "config.json")
    print(f"\nsaved {dst}  ({total/1e6:.2f}M params)")
    print(f"components: {list(net.keys())}")
    print("reminder: config must set load_only_params: true (diffusion/SLM start fresh)")


if __name__ == "__main__":
    main()
