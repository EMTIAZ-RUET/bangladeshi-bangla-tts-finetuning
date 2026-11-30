#!/usr/bin/env python3
"""
Audit Bangla espeak-ng phonemes against Kokoro-82M's 178-token vocab.
=====================================================================
Run BEFORE full dataset formatting (validate-everything rule). It phonemizes a
sample of your transcripts with misaki's espeak Bangla G2P and reports every
character espeak produces that is NOT in Kokoro's vocab, with frequency — so you
know exactly what to add to FIXUPS in format_bangla_dataset.py (remap to a near
phoneme) vs. safely drop.

Usage:
    python scripts/audit_bangla_phonemes.py \
        --metadata /workspace/downloaded_dataset/metadata_train.csv \
        --sample 3000
"""
import argparse, csv, sys, unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kokoro_symbols import dicts as KOKORO_VOCAB
VOCAB = set(KOKORO_VOCAB.keys())


def find_col(cols, *names):
    low = [c.lower().strip() for c in cols]
    for n in names:
        if n in low:
            return low.index(n)
    for n in names:
        for i, c in enumerate(low):
            if n in c:
                return i
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--sample", type=int, default=3000, help="rows to phonemize for the audit")
    ap.add_argument("--delimiter", default=None)
    args = ap.parse_args()

    raw = open(args.metadata, encoding="utf-8").read().splitlines()
    delim = args.delimiter or ("|" if "|" in raw[0] else ("\t" if "\t" in raw[0] else ","))
    rows = list(csv.reader(raw, delimiter=delim))
    header = rows[0]
    ti = find_col(header, "text", "transcript", "sentence", "transcription")
    if ti is None:
        sys.exit(f"no text column in {header}")
    texts = [r[ti].strip() for r in rows[1:] if len(r) > ti and r[ti].strip()][: args.sample]
    print(f"auditing {len(texts):,} transcripts through misaki espeak bn ...")

    from bangla_g2p import get_bangla_g2p
    g2p = get_bangla_g2p()

    in_vocab, oov = Counter(), Counter()
    fails = 0
    for t in texts:
        try:
            ps = g2p(t)
        except Exception:
            fails += 1
            continue
        for ch in ps:
            (in_vocab if ch in VOCAB else oov)[ch] += 1

    print(f"\ndistinct in-vocab phonemes used: {len(in_vocab)} / 178")
    print(f"g2p failures: {fails}")
    if not oov:
        print("\n✅ NO out-of-vocab characters. espeak-bn output fits Kokoro's vocab cleanly.")
        return
    print(f"\n⚠️  OUT-OF-VOCAB characters ({len(oov)} distinct) — decide remap vs drop:")
    print(f"    {'char':<6}{'code':<10}{'count':>8}  unicode-name")
    for ch, n in oov.most_common():
        print(f"    {ch!r:<6}U+{ord(ch):04X}{'':<3}{n:>8}  {unicodedata.name(ch, '?')}")
    print("\nAdd meaningful ones to FIXUPS in format_bangla_dataset.py, e.g.")
    print("    FIXUPS = { 'X': 'nearest_kokoro_symbol', 'Y': '' }  # '' = drop")


if __name__ == "__main__":
    main()
