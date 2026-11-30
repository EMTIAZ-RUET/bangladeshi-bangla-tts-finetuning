#!/usr/bin/env python3
"""
Convert Bangla text-audio pairs into the LJSpeech layout the toolkit expects, with the
pre-flight guards that prevent wasted GPU runs (see chatterbox_ft/PROCESS.md).
=====================================================================================
Output (matches src/config.py: csv_path=./MyTTSDataset/metadata.csv, wav_dir=./MyTTSDataset/wavs):
    MyTTSDataset/metadata.csv    lines:  ID|RawText|NormText   (pipe-delimited, NO header)
    MyTTSDataset/wavs/<ID>.wav   mono WAV (toolkit resamples to 16k for training; outputs 24k)

Guards applied (each maps to a documented failure mode):
  * min-dur >= prompt_duration(3.0s): shorter clips get a ZERO-PADDED (silence) conditioning
    prompt -> degraded/collapsed conditioning. Default 3.5s.
  * max-dur << 34s: clips over ~34s are truncated past the stop token -> model never learns to
    stop -> runaway gibberish. Default 12s (well clear).
  * max-text-chars: text longer than ~254 tokens is silently truncated -> text<->audio
    misalignment. We drop over-long rows. Default 220.
  * strips '|' from text (toolkit parses metadata with QUOTE_NONE; a stray '|' shifts columns).
  * unique IDs: duplicate IDs would overwrite each other's preprocessed .pt. We assert uniqueness.
  * language tag: prepends [bn] to NormText (train) — omitting it risks 'run-on multilingual'
    output. Prepend the SAME tag at inference.
  * optional --denoise: reference/clip noise bakes into the cloned voice; ffmpeg-clean if requested.

Two input modes:
  A) CSV has an audio-path column  -> path-based (give --audio-root).
  B) CSV has only an id column (e.g. tier_a scripts) -> id-based: audio at <audio-root>/<id>.<ext>
     (use --audio-by-id; needs the matching audio to exist, keyed by id).

Usage (id-based, tier_a-style):
    python scripts/make_ljspeech_bangla.py \
        --metadata tier_a_scripts_final.csv --audio-root /path/to/wavs \
        --audio-by-id --id-col id --text-col normalized_text --audio-ext wav \
        --out-dir ./MyTTSDataset --min-dur 3.5 --max-dur 12 --max-text-chars 220 --workers 16
"""
import argparse, csv, os, re, sys, subprocess, shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

csv.field_size_limit(10**7)
BENGALI_DIGITS = {"০":"শূন্য","১":"এক","২":"দুই","৩":"তিন","৪":"চার",
                  "৫":"পাঁচ","৬":"ছয়","৭":"সাত","৮":"আট","৯":"নয়"}

def find_col(cols, *names):
    low=[c.lower().strip() for c in cols]
    for n in names:
        if n in low: return low.index(n)
    for n in names:
        for i,c in enumerate(low):
            if n in c: return i
    return None

def clean_text(t, normalize_digits=False):
    t = t.replace("|", " ")                 # toolkit uses QUOTE_NONE: a '|' would shift columns
    t = re.sub(r"\s+", " ", t).strip()
    if normalize_digits:
        t = "".join(BENGALI_DIGITS.get(c, c) for c in t)
    return t

# module-level worker (picklable). denoise_filter="" => plain resample; else ffmpeg with that filter.
def _convert(src, dst, sr, denoise_filter):
    if os.path.exists(dst) and os.path.getsize(dst) > 1024:
        try:
            import soundfile as sf; return sf.info(dst).duration
        except Exception: pass
    try:
        if denoise_filter:
            r = subprocess.run(["ffmpeg","-y","-i",src,"-ac","1","-ar",str(sr),
                                "-af",denoise_filter,"-sample_fmt","s16",dst],
                               capture_output=True)
            if r.returncode != 0: return None
            import soundfile as sf; return sf.info(dst).duration
        import librosa, soundfile as sf
        wav,_ = librosa.load(src, sr=sr, mono=True)
        sf.write(dst, wav, sr, subtype="PCM_16"); return len(wav)/sr
    except Exception as e:
        sys.stderr.write(f"[audio-fail] {src}: {e}\n"); return None

def resolve_audio(rc, audio_root, by_id, exts):
    """Return an existing audio path for record rc, or None."""
    if not by_id and rc["audiorel"]:
        rel = rc["audiorel"]
        cand = rel if os.path.isabs(rel) else os.path.join(audio_root, rel)
        if os.path.exists(cand): return cand
        alt = os.path.join(audio_root, "wavs", os.path.basename(rel))
        return alt if os.path.exists(alt) else None
    # id-based
    for ext in exts:
        cand = os.path.join(audio_root, f"{rc['id']}.{ext}")
        if os.path.exists(cand): return cand
    return None

def main():
    ap=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--audio-root", required=True)
    ap.add_argument("--out-dir", default="./MyTTSDataset")
    ap.add_argument("--audio-by-id", action="store_true", help="find audio at <audio-root>/<id>.<ext>")
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--text-col", default=None, help="text column (default: normalized_text/text/last)")
    ap.add_argument("--audio-ext", default="wav,mp3,flac,m4a", help="comma exts to try in id mode")
    ap.add_argument("--sr", type=int, default=24000)
    ap.add_argument("--min-dur", type=float, default=6.0, help="the loss MASKS the first ~3s (the prompt), "
                    "so scored signal = dur-3s; keep clips >=6s (ideal 6-12s) or most of the clip trains nothing")
    ap.add_argument("--max-dur", type=float, default=12.0, help="<< 34s so the stop token is never truncated")
    ap.add_argument("--max-text-chars", type=int, default=220, help="drop rows longer than this (text-truncation guard)")
    ap.add_argument("--lang-tag", default="[bn]", help="prepended to NormText for training ('' to disable)")
    ap.add_argument("--normalize-digits", action="store_true")
    ap.add_argument("--denoise", action="store_true", help="ffmpeg-clean audio (needs ffmpeg)")
    ap.add_argument("--delimiter", default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--limit", type=int, default=None)
    args=ap.parse_args()

    denoise_filter = ""
    if args.denoise:
        if not shutil.which("ffmpeg"): sys.exit("--denoise needs ffmpeg on PATH")
        denoise_filter = "highpass=f=70,afftdn=nr=12:nt=w:om=o,lowpass=f=11000"

    out=Path(args.out_dir); wavs=out/"wavs"; wavs.mkdir(parents=True, exist_ok=True)
    raw=open(args.metadata, encoding="utf-8").read().splitlines()
    delim=args.delimiter or ("|" if "|" in raw[0] else ("\t" if "\t" in raw[0] else ","))
    rows=list(csv.reader(raw, delimiter=delim)); header=rows[0]
    ai=find_col(header,"audio","audio_file","path","file","filename","wav","audio_path")
    ii=find_col(header, args.id_col, "id")
    ti=(header.index(args.text_col) if args.text_col and args.text_col in header
        else find_col(header,"normalized_text","norm_text","text","transcript","sentence"))
    if ti is None: sys.exit(f"no text column in {header}")
    by_id = args.audio_by_id or ai is None
    if by_id and ii is None: sys.exit(f"id-based mode needs an id column; header={header}")
    if not by_id and ai is None: sys.exit(f"no audio column; use --audio-by-id. header={header}")
    print(f"mode: {'ID-BASED (<root>/<id>.<ext>)' if by_id else 'PATH-BASED'} | text col: {header[ti]!r}")
    exts=[e.strip() for e in args.audio_ext.split(",")]
    data=rows[1:]
    if args.limit: data=data[:args.limit]

    recs=[]; seen=set(); dup=0; toolong=0
    for r in data:
        if len(r)<=max(ti, ii or 0, ai or 0): continue
        text=clean_text(r[ti], args.normalize_digits)
        if len(text) < 2: continue
        if len(text) > args.max_text_chars: toolong+=1; continue
        rid = (r[ii].strip() if ii is not None else Path(r[ai]).stem)
        if rid in seen: dup+=1; continue
        seen.add(rid)
        # non-numeric prefix: the toolkit reads metadata with pd.read_csv(quoting=3) and NO dtype=str,
        # so a zero-padded numeric id ("00001") is type-inferred to int -> str(row[0])=="1" -> wav
        # lookup "1.wav" fails and the row is silently dropped. "u_" guarantees an object/str column.
        out_id = f"u_{rid}"
        recs.append({"id":rid, "out_id":out_id, "audiorel": (r[ai].strip() if ai is not None else ""),
                     "dst":str(wavs/f"{out_id}.wav"), "text":text})
    print(f"rows kept for processing: {len(recs):,}  (dropped: too-long-text={toolong}, dup-id={dup})")

    # resolve audio paths (serial, cheap) then convert in parallel
    missing=0
    for rc in recs:
        rc["src"]=resolve_audio(rc, args.audio_root, by_id, exts)
        if rc["src"] is None: missing+=1
    recs=[rc for rc in recs if rc["src"]]
    if missing: print(f"!! {missing} rows had NO matching audio (skipped). Is the audio present + keyed correctly?")
    if not recs: sys.exit("No audio found. For tier_a-style text-only CSVs you must supply the matching wavs "
                          "(one per id) via --audio-root + --audio-by-id.")

    print(f"converting {len(recs):,} clips ({args.workers} workers, {args.sr}Hz mono{', denoise' if denoise_filter else ''})...")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs={ex.submit(_convert, rc["src"], rc["dst"], args.sr, denoise_filter):rc for rc in recs}
        for i,f in enumerate(as_completed(futs)):
            futs[f]["dur"]=f.result()
            if (i+1)%2000==0: print(f"  {i+1:,}/{len(recs):,}")

    kept=[]; short=long=fail=0
    for rc in recs:
        d=rc.get("dur")
        if d is None: fail+=1; continue
        if d<args.min_dur: short+=1; continue
        if d>args.max_dur: long+=1; continue
        kept.append(rc)

    tag=args.lang_tag or ""
    with open(out/"metadata.csv","w",encoding="utf-8") as f:
        for rc in kept:
            f.write(f'{rc["out_id"]}|{rc["text"]}|{tag}{rc["text"]}\n')  # NormText carries the [bn] tag

    tot=sum(rc["dur"] for rc in kept)
    print(f"\nDATASET READY -> {out}")
    print(f"  kept       : {len(kept):,}  ({tot/3600:.1f} h)")
    print(f"  dropped    : short(<{args.min_dur}s)={short} long(>{args.max_dur}s)={long} audio_fail={fail}")
    print(f"  lang tag   : NormText prepended with {tag!r} (prepend the SAME at inference)")
    print(f"  metadata.csv (ID|RawText|NormText, no header), wavs/<ID>.wav")
    print(f"  config: ljspeech=True, csv_path=./MyTTSDataset/metadata.csv, wav_dir=./MyTTSDataset/wavs")

if __name__=="__main__":
    main()
