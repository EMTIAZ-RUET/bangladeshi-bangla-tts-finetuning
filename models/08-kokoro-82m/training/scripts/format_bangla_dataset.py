#!/usr/bin/env python3
"""
Format a Bangla text-audio dataset into the Kokoro/StyleTTS2 training layout.
=============================================================================
We ALREADY have text-audio pairs (unlike kikiri's Polly pipeline which has to
transcribe + filter + cluster first), so this replaces kikiri's
`prepare_dataset.py format` step for Bangla.

Input : a metadata CSV with columns for audio-file, text, and (optional) speaker.
Output: the exact layout kikiri's `prepare_training.py` expects:
    dataset/audio/<speaker>/<stem>.wav   (24 kHz, mono, 16-bit PCM)
    dataset/metadata.csv                 (header: filename|text|speaker)
    dataset/phonemes.csv                 (header: filename|ipa)

G2P: misaki + espeak-ng Bangla (language='bn') — the SAME phonemizer Kokoro uses
at inference, so train/inference stay consistent. Phonemes are validated against
Kokoro's 178-token vocab (kokoro_symbols.py); out-of-vocab chars are remapped via
FIXUPS or dropped (and always reported so you can extend FIXUPS — run
audit_bangla_phonemes.py first).

Usage:
    python scripts/format_bangla_dataset.py \
        --metadata /workspace/downloaded_dataset/metadata_train.csv \
        --audio-root /workspace/downloaded_dataset \
        --out-dir ./dataset \
        --speaker bn_speaker0 \
        --workers 16
"""
import argparse, csv, os, sys, unicodedata
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# --- Kokoro 178-token vocab (index mapping matters; see kokoro_symbols.py) ----
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kokoro_symbols import dicts as KOKORO_VOCAB          # {symbol: id}
VOCAB = set(KOKORO_VOCAB.keys())

# --- Bangla phoneme fixups: espeak-ng 'bn' output -> nearest Kokoro symbol -----
# NOTE: espeak-ng puts the nasal tilde as U+0303 which IS in Kokoro vocab (id 17),
# so we KEEP it (unlike the LibriTTS/StyleTTS2 path where we remapped it to ↑).
# Seed with brackets/markers espeak sometimes emits; EXTEND this after running
# audit_bangla_phonemes.py on your corpus. Empty string = drop the char.
FIXUPS = {
    "(": "", ")": "", "[": "", "]": "",   # espeak language-switch/annotation brackets
    "‖": "", "|": "",                      # stray phrase markers
    "͡": "",                          # combining double inverted breve (tie), if emitted
}
# ⚠️ These are all DROPS ("") — safe: they never change a phoneme, and (verified) espeak-bn on the
# real corpus emits 0 out-of-vocab chars, so FIXUPS rarely fires. If you ever add a REMAP (e.g.
# {"x":"y"}), you MUST mirror it in make_bangla_lists.py (OOD) and test_inference_bangla.py, or
# training and inference phonemes will diverge. Keep FIXUPS drop-only unless you update all three.


def normalize_phonemes(ps: str):
    """Apply FIXUPS, then keep only chars in Kokoro's 178 vocab.
    Returns (clean_string, dropped_char_counter)."""
    from collections import Counter
    out, dropped = [], Counter()
    for ch in ps:
        if ch in FIXUPS:
            rep = FIXUPS[ch]
            if rep:
                out.append(rep)
            continue
        if ch in VOCAB:
            out.append(ch)
        else:
            dropped[ch] += 1
    return "".join(out), dropped


def find_col(cols, *names):
    low = [c.lower().strip() for c in cols]
    for n in names:                       # exact match first
        if n in low:
            return low.index(n)
    for n in names:                       # then substring
        for i, c in enumerate(low):
            if n in c:
                return i
    return None


# ---- worker: resample+encode one clip (module-level so it is picklable) ------
def _convert_audio(src, dst, target_sr=24000):
    import librosa, soundfile as sf
    if os.path.exists(dst) and os.path.getsize(dst) > 1024:
        return True
    try:
        wav, _ = librosa.load(src, sr=target_sr, mono=True)      # resample -> 24k mono
        sf.write(dst, wav, target_sr, subtype="PCM_16")          # 16-bit PCM
        return True
    except Exception as e:
        sys.stderr.write(f"[audio-fail] {src}: {e}\n")
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", required=True, help="CSV with audio/text[/speaker] columns")
    ap.add_argument("--audio-root", required=True, help="root dir the audio paths are relative to")
    ap.add_argument("--out-dir", default="./dataset")
    ap.add_argument("--speaker", default="bn_speaker0", help="default speaker id if CSV has none")
    ap.add_argument("--delimiter", default=None, help="CSV delimiter (auto-sniff if omitted)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--limit", type=int, default=None, help="only first N rows (smoke test)")
    args = ap.parse_args()

    out = Path(args.out_dir); audio_out = out / "audio"; audio_out.mkdir(parents=True, exist_ok=True)

    # ---- read metadata + detect columns --------------------------------------
    raw = open(args.metadata, encoding="utf-8").read().splitlines()
    if not raw:
        sys.exit("empty metadata")
    delim = args.delimiter or ("|" if "|" in raw[0] else ("\t" if "\t" in raw[0] else ","))
    rows = list(csv.reader(raw, delimiter=delim))
    header = rows[0]
    ai = find_col(header, "audio", "audio_file", "path", "file", "filename", "wav", "audio_path")
    ti = find_col(header, "text", "transcript", "sentence", "transcription")
    si = find_col(header, "speaker", "spk", "speaker_id", "voice")
    if ai is None or ti is None:
        sys.exit(f"could not locate audio/text columns in header: {header}")
    print(f"columns: audio={header[ai]!r} text={header[ti]!r} speaker={header[si] if si is not None else '(default)'}")
    data = rows[1:]
    if args.limit:
        data = data[:args.limit]

    # ---- G2P (misaki espeak bn, with phonemizer fallback) --------------------
    from bangla_g2p import get_bangla_g2p
    g2p = get_bangla_g2p()

    # ---- pass 1: schedule audio conversion in parallel -----------------------
    jobs, records = [], []
    for r in data:
        if len(r) <= max(ai, ti):
            continue
        src_rel = r[ai].strip()
        text = r[ti].strip()
        spk = (r[si].strip() if (si is not None and len(r) > si and r[si].strip()) else args.speaker)
        if not src_rel or not text:
            continue
        src = src_rel if os.path.isabs(src_rel) else os.path.join(args.audio_root, src_rel)
        if not os.path.exists(src):
            # try common subdir
            alt = os.path.join(args.audio_root, "wavs", os.path.basename(src_rel))
            src = alt if os.path.exists(alt) else src
        stem = Path(src_rel).stem
        (audio_out / spk).mkdir(parents=True, exist_ok=True)
        rel = f"{spk}/{stem}.wav"
        dst = str(audio_out / rel)
        records.append({"src": src, "rel": rel, "dst": dst, "text": text, "spk": spk})

    print(f"clips to process: {len(records):,}  |  converting audio ({args.workers} workers)...")
    ok = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_convert_audio, rec["src"], rec["dst"]): rec for rec in records}
        for i, fut in enumerate(as_completed(futs)):
            rec = futs[fut]; rec["audio_ok"] = fut.result()
            ok += 1 if rec["audio_ok"] else 0
            if (i + 1) % 2000 == 0:
                print(f"  audio {i + 1:,}/{len(records):,}")
    print(f"audio converted: {ok:,}/{len(records):,}")

    # ---- pass 2: phonemize + normalize (serial; espeak is fast, keeps order) --
    from collections import Counter
    dropped_total = Counter()
    meta_rows, phon_rows, g2p_fail, empty = [], [], 0, 0
    for i, rec in enumerate(records):
        if not rec.get("audio_ok"):
            continue
        try:
            ps = g2p(rec["text"])
        except Exception:
            g2p_fail += 1
            continue
        clean, dropped = normalize_phonemes(ps)
        dropped_total.update(dropped)
        if len(clean.strip()) < 3:
            empty += 1
            continue
        meta_rows.append(f'{rec["rel"]}|{rec["text"]}|{rec["spk"]}')
        phon_rows.append(f'{rec["rel"]}|{clean}')
        if (i + 1) % 5000 == 0:
            print(f"  g2p {i + 1:,}/{len(records):,}")

    (out / "metadata.csv").write_text("filename|text|speaker\n" + "\n".join(meta_rows) + "\n", encoding="utf-8")
    (out / "phonemes.csv").write_text("filename|ipa\n" + "\n".join(phon_rows) + "\n", encoding="utf-8")

    print(f"\nDATASET READY -> {out}")
    print(f"  usable clips : {len(meta_rows):,}")
    print(f"  g2p failures : {g2p_fail}   short/empty phonemes: {empty}")
    print(f"  metadata.csv , phonemes.csv , audio/<speaker>/*.wav")
    if dropped_total:
        print("\n  !! OUT-OF-VOCAB chars that were dropped (add to FIXUPS if meaningful):")
        for ch, n in dropped_total.most_common(40):
            print(f"     {ch!r}  U+{ord(ch):04X}  {unicodedata.name(ch,'?'):<28} x{n}")
        print("  -> run scripts/audit_bangla_phonemes.py, then extend FIXUPS and re-run.")
    else:
        print("  all phonemes were in Kokoro's 178-token vocab. ✅")


if __name__ == "__main__":
    main()
