#!/usr/bin/env python3
"""
Prepare a Bangla text-audio dataset for StyleTTS 2 (Kokoro-base) multi-speaker fine-tuning.

What it does
------------
1. Reads your metadata (audio path + transcript [+ optional speaker]).
2. Resamples every clip to 24 kHz mono (StyleTTS 2 / Kokoro rate), optional silence trim.
3. Phonemizes the transcript to IPA via espeak-ng Bangla (`bn`).
4. Filters clips by duration.
5. Builds StyleTTS 2 filelists: train_list.txt / val_list.txt / OOD_texts.txt
   in the format:   wavname.wav|<ipa phonemes>|<speaker_int_id>
6. Writes speakers.json (string speaker -> int id) for reference.

Input metadata formats accepted
-------------------------------
A) Pipe-delimited, no header (LJSpeech-style, recommended):
       path/to/clip1.wav|আমি বাংলায় কথা বলি|spk_01
       path/to/clip2.wav|আরেকটি বাক্য|spk_02
   Speaker column is OPTIONAL. Omit it for single-speaker, or when you want all clips treated as one.
B) CSV/TSV WITH a header row containing columns named like audio/path/file, text/transcript, speaker.
   Delimiter auto-detected from --delimiter (default '|').

Audio paths in metadata may be absolute, or relative to --audio-root.

Example
-------
    python scripts/prepare_dataset.py \
        --metadata /data/bangla/metadata.csv \
        --audio-root /data/bangla/wavs \
        --out-dir Data \
        --val-size 300 --workers 8 --trim-silence
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import soundfile as sf
from tqdm import tqdm

# librosa is imported lazily inside the worker to keep the main process light.

TARGET_SR = 24000


# --------------------------------------------------------------------------- #
# Metadata parsing
# --------------------------------------------------------------------------- #
def parse_metadata(path, delimiter):
    """Return list of dicts: {'audio': str, 'text': str, 'speaker': str|None}."""
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()]
    if not lines:
        sys.exit(f"[fatal] metadata file is empty: {path}")

    header = lines[0].lower()
    has_header = any(k in header for k in ("audio", "path", "file", "wav")) and (
        "text" in header or "transcript" in header or "sentence" in header
    )

    records = []
    if has_header:
        cols = [c.strip().lower() for c in lines[0].split(delimiter)]

        def find(*names):
            for n in names:            # exact match first
                if n in cols:
                    return cols.index(n)
            for n in names:            # substring fallback (e.g. "audio_file" matches "audio")
                for i, c in enumerate(cols):
                    if n in c:
                        return i
            return None

        ai = find("audio", "path", "file", "filename", "wav", "audio_path", "audio_file")
        ti = find("text", "transcript", "sentence", "transcription")
        si = find("speaker", "speaker_id", "spk", "client_id")
        if ai is None or ti is None:
            sys.exit("[fatal] header found but could not locate audio/text columns.")
        for ln in lines[1:]:
            p = ln.split(delimiter)
            if len(p) <= max(ai, ti):
                continue
            records.append({
                "audio": p[ai].strip(),
                "text": p[ti].strip(),
                "speaker": p[si].strip() if si is not None and len(p) > si else None,
            })
    else:
        # positional: audio|text[|speaker]
        for ln in lines:
            p = ln.split(delimiter)
            if len(p) < 2:
                continue
            records.append({
                "audio": p[0].strip(),
                "text": p[1].strip(),
                "speaker": p[2].strip() if len(p) >= 3 and p[2].strip() else None,
            })
    return records


# --------------------------------------------------------------------------- #
# Audio worker
# --------------------------------------------------------------------------- #
def process_audio(args):
    """Resample one clip to 24 kHz mono; return (idx, duration_sec) or (idx, None).
    RESUMABLE: if the resampled dst already exists, just read its duration (no re-resample)."""
    idx, src, dst, trim = args
    try:
        # resume: reuse already-resampled output (fast metadata read, skips re-resampling)
        if os.path.exists(dst) and os.path.getsize(dst) > 1024:
            info = sf.info(dst)
            return idx, info.frames / float(info.samplerate)
        import librosa
        wav, _ = librosa.load(src, sr=TARGET_SR, mono=True)
        if trim:
            wav, _ = librosa.effects.trim(wav, top_db=30)
        if wav.size == 0:
            return idx, None
        peak = float(np.max(np.abs(wav)))
        if peak > 0:
            wav = 0.95 * wav / peak  # peak-normalize
        sf.write(dst, wav.astype(np.float32), TARGET_SR, subtype="PCM_16")
        return idx, len(wav) / TARGET_SR
    except Exception as e:  # noqa: BLE001
        return idx, f"ERR:{e}"


# --------------------------------------------------------------------------- #
# Phonemization
# --------------------------------------------------------------------------- #
def phonemize_bangla(texts, workers):
    from phonemizer.backend import EspeakBackend
    from phonemizer.separator import Separator

    backend = EspeakBackend(
        language="bn",
        preserve_punctuation=True,
        with_stress=True,
        language_switch="remove-flags",
    )
    # one IPA string per input; no explicit phoneme separators (StyleTTS2 reads char-level)
    sep = Separator(phone="", word=" ", syllable="")
    return backend.phonemize(texts, separator=sep, strip=True, njobs=max(1, workers))


# --------------------------------------------------------------------------- #
# Phoneme normalization into StyleTTS2's FIXED 178-symbol table.
#
# n_token MUST stay 178: the pretrained LibriTTS text_encoder embedding AND the
# pretrained PL-BERT (vocab_size=178) are both hard-fixed at 178. Extending the
# vocab would crash warm-start (embedding size mismatch) and PL-BERT (index OOR).
# So we map espeak-bn output INTO the existing table instead of growing it.
#
# Empirically (audited on 12k real transcripts) only 5 chars fall outside the
# table: ( ) [ ] (junk punctuation) and ̃ U+0303 (vowel nasalization, ~6% of lines).
# We strip the junk and remap nasalization to an unused-in-Bangla in-vocab symbol
# (↑) so the model still LEARNS the nasal contrast rather than silently losing it.
# --------------------------------------------------------------------------- #
_PAD = "$"
_PUNCT = ';:,.!?¡¿—…"«»“” '
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_IPA = ("ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺ"
        "ɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ")
STYLETTS2_VOCAB = set([_PAD] + list(_PUNCT) + list(_LETTERS) + list(_IPA))
# combining tilde (nasalization) -> '↑' (in-vocab, never emitted by espeak bn)
_REMAP = {"̃": "↑"}


def normalize_to_vocab(ph):
    """Map a phoneme string into the fixed 178-symbol table. Returns (clean_str, n_dropped)."""
    out, dropped = [], 0
    for ch in ph:
        if ch in _REMAP:
            out.append(_REMAP[ch])
        elif ch in STYLETTS2_VOCAB:
            out.append(ch)
        else:
            dropped += 1  # unknown/junk char (e.g. brackets) -> drop
    return "".join(out), dropped


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--audio-root", default="", help="prefix for relative audio paths")
    ap.add_argument("--out-dir", default="Data", help="output dir (gets wavs/ + *_list.txt)")
    ap.add_argument("--delimiter", default="|")
    ap.add_argument("--val-size", type=int, default=300, help="clips held out for validation")
    ap.add_argument("--ood-size", type=int, default=500, help="lines for OOD_texts.txt")
    ap.add_argument("--min-dur", type=float, default=1.0, help="drop clips shorter than this (s)")
    ap.add_argument("--max-dur", type=float, default=15.0, help="drop clips longer than this (s)")
    ap.add_argument("--min-chars", type=int, default=2, help="drop transcripts shorter than this")
    ap.add_argument("--trim-silence", action="store_true", help="trim leading/trailing silence")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    args = ap.parse_args()

    wav_dir = os.path.join(args.out_dir, "wavs")
    os.makedirs(wav_dir, exist_ok=True)

    print(f"[1/5] reading metadata: {args.metadata}")
    records = parse_metadata(args.metadata, args.delimiter)
    print(f"      {len(records)} raw rows")

    # resolve paths + assign output names
    jobs, kept = [], []
    for i, r in enumerate(records):
        if len(r["text"]) < args.min_chars:
            continue
        src = r["audio"] if os.path.isabs(r["audio"]) else os.path.join(args.audio_root, r["audio"])
        if not os.path.isfile(src):
            continue
        name = f"{i:08d}.wav"
        jobs.append((i, src, os.path.join(wav_dir, name), args.trim_silence))
        kept.append({"name": name, "text": r["text"], "speaker": r["speaker"] or "spk_default"})
    print(f"      {len(kept)} rows with existing audio + valid text")
    if not kept:
        sys.exit("[fatal] nothing to process — check --audio-root and metadata paths.")

    print(f"[2/5] resampling -> {TARGET_SR} Hz mono  (workers={args.workers})")
    durations = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_audio, j) for j in jobs]
        for fut in tqdm(as_completed(futs), total=len(futs), unit="clip"):
            idx, dur = fut.result()
            durations[idx] = dur

    # filter by duration
    final = []
    n_err = n_dur = 0
    for (idx, *_), rec in zip(jobs, kept):
        d = durations.get(idx)
        if d is None or isinstance(d, str):
            n_err += 1
            continue
        if d < args.min_dur or d > args.max_dur:
            n_dur += 1
            continue
        rec["dur"] = d
        final.append(rec)
    print(f"      kept {len(final)}  (dropped {n_err} audio-errors, {n_dur} out-of-duration)")
    total_hours = sum(r["dur"] for r in final) / 3600.0
    print(f"      total usable audio: {total_hours:.1f} hours")

    print(f"[3/5] phonemizing {len(final)} transcripts with espeak-ng 'bn'")
    phon = phonemize_bangla([r["text"] for r in final], args.workers)
    clean = []
    total_dropped = 0
    for r, ph in zip(final, phon):
        ph = (ph or "").strip()
        ph, ndrop = normalize_to_vocab(ph)   # fold into fixed 178-symbol table
        ph = ph.strip()
        total_dropped += ndrop
        if ph:
            r["phon"] = ph
            clean.append(r)
    print(f"      {len(clean)} clips have non-empty phonemes "
          f"(normalized to 178-vocab; {total_dropped} out-of-vocab chars dropped)")

    print("[4/5] building speaker map")
    spk_ids = sorted({r["speaker"] for r in clean})
    spk_map = {s: i for i, s in enumerate(spk_ids)}
    print(f"      {len(spk_map)} speakers")
    with open(os.path.join(args.out_dir, "speakers.json"), "w", encoding="utf-8") as f:
        json.dump(spk_map, f, ensure_ascii=False, indent=2)

    print("[5/5] writing filelists")
    # deterministic shuffle via sorted name, then stride split (no RNG -> reproducible)
    clean.sort(key=lambda r: r["name"])
    val = clean[:: max(1, len(clean) // max(1, args.val_size))][: args.val_size]
    val_names = {r["name"] for r in val}
    train = [r for r in clean if r["name"] not in val_names]

    def write_list(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(f"{r['name']}|{r['phon']}|{spk_map[r['speaker']]}\n")

    write_list(os.path.join(args.out_dir, "train_list.txt"), train)
    write_list(os.path.join(args.out_dir, "val_list.txt"), val)
    # OOD list reuses phoneme field (index [1]); content is what matters, not the wav.
    write_list(os.path.join(args.out_dir, "OOD_texts.txt"), train[: args.ood_size])

    print("\nDONE")
    print(f"  train: {len(train)}   val: {len(val)}   ood: {min(args.ood_size, len(train))}")
    print(f"  speakers: {len(spk_map)}   audio: {total_hours:.1f} h")
    print(f"  files in: {args.out_dir}/  (wavs/, train_list.txt, val_list.txt, OOD_texts.txt, speakers.json)")
    print("\nNEXT: run scripts/audit_phonemes.py to get the correct n_token for the config.")


if __name__ == "__main__":
    main()
