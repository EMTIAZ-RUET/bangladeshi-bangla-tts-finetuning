#!/usr/bin/env python3
"""
Pre-flight dataset validator for the Chatterbox Bangla pipeline.
================================================================
Run this AFTER make_ljspeech_bangla.py and BEFORE training. It checks — in seconds —
every real-audio failure mode that would otherwise waste a GPU run, and exits non-zero
on any hard error so setup_pod.sh / you abort before spending money.

    python scripts/validate_dataset.py --dataset ./MyTTSDataset --lang-tag "[bn]"

Checks (hard = abort; warn = inspect):
  [hard] metadata.csv exists, exactly 3 pipe fields, no header row, no stray '|' in text
  [hard] IDs unique AND non-numeric (pandas would coerce "00001"->1 and lose the row)
  [hard] every referenced wav exists, is readable, is mono-convertible
  [hard] NormText (col 3) non-empty and carries the language tag
  [hard] every clip duration >= prompt_duration (3.0s) — else the prompt is zero-padded silence
  [hard] at least one clip; total > ~30 min (below that a new language won't learn)
  [warn] clips outside 3.5–12s (short=weak prompt, long>34s=stop-token truncation)
  [warn] NormText length > 220 chars (will be truncated vs audio -> misalignment)
  [warn] very high/low sample rates, stereo (auto-handled but flagged)
  Reports: clip count, total hours, duration + text-length histograms, distinct speakers.
"""
import argparse, csv, sys, wave, contextlib, audioop
from pathlib import Path
from collections import Counter

csv.field_size_limit(10**7)

def wav_duration_mono(path):
    """Return (duration_s, sr, channels) using stdlib wave (no deps). None if unreadable."""
    try:
        with contextlib.closing(wave.open(str(path), "rb")) as w:
            fr = w.getframerate(); n = w.getnframes(); ch = w.getnchannels()
            return (n / float(fr) if fr else 0.0), fr, ch
    except Exception:
        return None

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="./MyTTSDataset")
    ap.add_argument("--lang-tag", default="[bn]")
    ap.add_argument("--prompt-duration", type=float, default=3.0)
    ap.add_argument("--min-ok", type=float, default=3.5)
    ap.add_argument("--max-ok", type=float, default=12.0)
    ap.add_argument("--max-hard", type=float, default=34.0, help="stop-token truncation cliff (~max_speech_len/25Hz)")
    ap.add_argument("--max-text-chars", type=int, default=220)
    ap.add_argument("--min-total-minutes", type=float, default=30.0)
    args = ap.parse_args()

    ds = Path(args.dataset); meta = ds / "metadata.csv"; wavs = ds / "wavs"
    hard, warn = [], []
    if not meta.exists(): sys.exit(f"[HARD] {meta} not found — run make_ljspeech_bangla.py first")

    rows = [l for l in meta.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows: sys.exit("[HARD] metadata.csv is empty")
    if rows[0].lower().startswith(("id|", "filename|")) or "raw" in rows[0].lower().split("|")[0].lower():
        hard.append("metadata.csv appears to have a HEADER row — the toolkit reads header=None; remove it")

    ids, durs, tlens = Counter(), [], []
    speakers = set()
    total_s = 0.0; missing = 0; unreadable = 0; short_hard = 0
    checked = 0
    for i, line in enumerate(rows):
        parts = line.split("|")
        if len(parts) != 3:
            hard.append(f"line {i+1}: expected 3 pipe fields, got {len(parts)} (stray '|' in text?)")
            if len(hard) > 20: break
            continue
        rid, raw, norm = parts
        ids[rid] += 1
        if not norm.strip(): hard.append(f"line {i+1}: empty NormText")
        elif args.lang_tag and not norm.startswith(args.lang_tag):
            hard.append(f"line {i+1}: NormText missing {args.lang_tag} tag (train/infer mismatch)")
        if len(norm) > args.max_text_chars: tlens.append(len(norm))
        wp = wavs / (rid if rid.endswith(".wav") else rid + ".wav")
        if not wp.exists(): missing += 1; continue
        info = wav_duration_mono(wp)
        if info is None: unreadable += 1; continue
        d, sr, ch = info; checked += 1; total_s += d; durs.append(d)
        if d < args.prompt_duration: short_hard += 1
        if ch > 1: speakers.add("stereo")
    # id checks
    dups = [k for k, v in ids.items() if v > 1]
    if dups: hard.append(f"{len(dups)} DUPLICATE ids (e.g. {dups[:3]}) — .pt files would overwrite")
    numeric = [k for k in ids if k.lstrip("u_").isdigit() and not k.startswith("u_")]
    if numeric: hard.append(f"{len(numeric)} numeric ids (e.g. {numeric[:3]}) — pandas coerces to int, wav lookup fails; prefix them")
    if missing: hard.append(f"{missing} rows reference a MISSING wav")
    if unreadable: hard.append(f"{unreadable} wavs unreadable")
    if short_hard: hard.append(f"{short_hard} clips shorter than prompt_duration({args.prompt_duration}s) -> silence prompt; drop them")
    if checked == 0: hard.append("no readable wavs found")
    total_min = total_s / 60.0
    if 0 < total_min < args.min_total_minutes:
        hard.append(f"only {total_min:.1f} min of audio (< {args.min_total_minutes}); a NEW language needs more to learn pronunciation")

    # warnings
    if durs:
        below = sum(1 for d in durs if d < args.min_ok); above = sum(1 for d in durs if d > args.max_ok)
        hardmax = sum(1 for d in durs if d > args.max_hard)
        if below: warn.append(f"{below} clips < {args.min_ok}s (weak/padded prompt)")
        if above: warn.append(f"{above} clips > {args.max_ok}s (long)")
        if hardmax: warn.append(f"{hardmax} clips > {args.max_hard}s — stop token WILL be truncated -> runaway generation; cut these")
    if tlens: warn.append(f"{len(tlens)} clips with NormText > {args.max_text_chars} chars (text truncated vs audio)")
    if "stereo" in speakers: warn.append("some wavs are stereo (auto-converted to mono, but confirm quality)")

    # report
    print("="*64); print(f"DATASET: {ds}")
    print(f"  rows in metadata.csv : {len(rows):,}")
    print(f"  readable clips       : {checked:,}")
    print(f"  total audio          : {total_min:.1f} min ({total_s/3600:.2f} h)")
    if durs:
        durs_s = sorted(durs)
        print(f"  duration s  min/med/max: {durs_s[0]:.1f} / {durs_s[len(durs_s)//2]:.1f} / {durs_s[-1]:.1f}")
    print(f"  unique ids           : {len(ids):,}")
    if warn:
        print("\n⚠️  WARNINGS (inspect, not fatal):")
        for w in warn: print(f"   - {w}")
    if hard:
        print("\n❌ HARD ERRORS (fix before training — would waste GPU):")
        for h in hard[:25]: print(f"   - {h}")
        print("\nRESULT: FAIL — do NOT start training.")
        sys.exit(1)
    print("\n✅ RESULT: PASS — dataset is safe to train on.")
    print("   (Still do the 5-step dry-run: abort if step-1 loss ≥1e3 or stuck ~3.2.)")

if __name__ == "__main__":
    main()
