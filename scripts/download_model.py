"""Download any Bangladeshi Bangla TTS model or dataset from Hugging Face by a short name.

    python scripts/download_model.py --list
    python scripts/download_model.py banglabox --out banglabox
    python scripts/download_model.py checkpoints --include "deploy/*" --out kit
"""
import argparse
from huggingface_hub import snapshot_download

REPOS = {
    "banglabox": ("EMTIAZZ/banglabox-bangladeshi-bangla-tts", "model", "01 BanglaBox: Chatterbox + LoRA (paper)"),
    "chatterbox-888k": ("EMTIAZZ/bangladeshi-bangla-tts-chatterbox-888k", "model", "02 Chatterbox full fine-tune"),
    "xtts": ("EMTIAZZ/bangladeshi-bangla-tts-xtts-v2", "model", "03 XTTS v2 (voice cloning)"),
    "xtts-checkpoints": ("EMTIAZZ/bangladeshi-bangla-tts-xtts-v2-checkpoints", "model", "03 XTTS v2 training checkpoints"),
    "orpheus": ("EMTIAZZ/bangladeshi-bangla-tts-orpheus-3b-high-data", "model", "05 Orpheus 3B LoRA, high-data"),
    "orpheus-small": ("EMTIAZZ/bangladeshi-bangla-tts-orpheus-3b-small-data", "model", "05 Orpheus 3B LoRA, small-data"),
    "vits": ("EMTIAZZ/bangladeshi-bangla-tts-vits", "model", "06 VITS (CPU)"),
    "styletts2": ("EMTIAZZ/bangladeshi-bangla-tts-styletts2", "model", "07 StyleTTS 2"),
    "checkpoints": ("EMTIAZZ/bangladeshi-bangla-tts-training-checkpoints", "model", "08-11 research checkpoints (198 GB: use --include)"),
    "corpus": ("EMTIAZZ/banglabox-bangladeshi-bangla-corpus", "dataset", "BanglaBox corpus, 300,782 clips (47.8 GB)"),
    "eval": ("EMTIAZZ/banglabox-bangladeshi-bangla-eval", "dataset", "BanglaBox evaluation set"),
    "speakers": ("EMTIAZZ/bangladeshi-bangla-tts-dataset-speakers", "dataset", "58,474 clips, 9 speakers (gated)"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", nargs="?", help="short name, see --list")
    ap.add_argument("--out", default=None, help="local folder (default: the short name)")
    ap.add_argument("--include", nargs="*", default=None, help="only files matching these patterns")
    ap.add_argument("--list", action="store_true", help="show available names")
    a = ap.parse_args()
    if a.list or not a.name:
        for k, (rid, kind, desc) in REPOS.items():
            print(f"{k:18} {kind:8} {desc}\n{'':18} https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{rid}")
        return
    if a.name not in REPOS:
        raise SystemExit(f"unknown name {a.name!r}; run with --list")
    rid, kind, _ = REPOS[a.name]
    path = snapshot_download(rid, repo_type=kind, local_dir=a.out or a.name, allow_patterns=a.include)
    print("downloaded to", path)


if __name__ == "__main__":
    main()
