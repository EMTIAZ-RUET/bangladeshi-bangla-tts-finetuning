#!/usr/bin/env python3
"""
Build StyleTTS2 train/val lists + Bangla OOD texts.
===================================================
Bangla replacement for kikiri's `prepare_training.py prepare` (whose OOD
sentences are hard-coded German — using them for a Bangla model would feed the
Stage-2 SLM adversarial loss German phonemes, which is wrong).

Reads dataset/metadata.csv + dataset/phonemes.csv (from format_bangla_dataset.py)
and writes, into the training dir kikiri's config points at:
    train_list.txt   filename|ipa|speaker
    val_list.txt     filename|ipa|speaker
    OOD_texts.txt     Bangla IPA lines (out-of-domain, for SLM adversarial)

Usage:
    python scripts/make_bangla_lists.py \
        --dataset ./dataset --out ./training --val-ratio 0.02 --seed 42
"""
import argparse, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kokoro_symbols import dicts as KOKORO_VOCAB
VOCAB = set(KOKORO_VOCAB.keys())

# Out-of-domain Bangla sentences (NOT in training data) for the Stage-2 SLM
# adversarial texts. Broad phonetic coverage; edit freely.
OOD_BANGLA = [
    "বাংলাদেশ দক্ষিণ এশিয়ার একটি স্বাধীন ও সার্বভৌম রাষ্ট্র।",
    "আগামীকাল সকালে বৃষ্টি হতে পারে, তাই ছাতা সঙ্গে নিয়ে যাবেন।",
    "দ্রুত বাদামি শিয়ালটি অলস কুকুরের উপর দিয়ে লাফ দিল।",
    "আপনি কি দয়া করে আমাকে স্টেশনে যাওয়ার পথটি দেখাতে পারবেন?",
    "শিশুরা বাগানে আনন্দের সাথে খেলছে এবং জোরে হাসছে।",
    "বিজ্ঞানীরা সম্প্রতি একটি যুগান্তকারী আবিষ্কার করেছেন।",
    "সকালের নাস্তা চমৎকার ছিল, বিশেষ করে তাজা রুটি।",
    "সুন্দরবনে ঘুরে দেখার মতো অনেক সুন্দর জায়গা রয়েছে।",
    "বিশ্ববিদ্যালয়টি আন্তর্জাতিক শিক্ষার্থীদের জন্য নানা বিষয় প্রদান করে।",
    "বাইরে যাওয়ার সময় দয়া করে দরজায় তালা দিতে ভুলবেন না।",
    "ঢাকার বাণিজ্য মেলা তার বৈচিত্র্যময় পণ্যের জন্য বিখ্যাত।",
    "এই কাজটির জন্য বিশেষ যত্ন এবং মনোযোগ প্রয়োজন।",
    "ঢাকা থেকে চট্টগ্রামের ট্রেন যাত্রায় প্রায় ছয় ঘণ্টা লাগে।",
    "আপনি কি আমাকে বলতে পারবেন এই যন্ত্রটি কীভাবে কাজ করে?",
    "প্রতিষ্ঠানটি গত প্রান্তিকে রেকর্ড পরিমাণ মুনাফা অর্জন করেছে।",
    "গ্রন্থাগারটি শনিবার থেকে বৃহস্পতিবার সকাল আট থেকে রাত আটটা পর্যন্ত খোলা থাকে।",
    "দেরির জন্য দুঃখিত, আজ রাস্তায় যানজট অনেক বেশি ছিল।",
    "পদ্মা নদীর উপর নতুন সেতুটি আগামী বছর সম্পন্ন হবে।",
    "আপনি কি কখনো সরাসরি রবীন্দ্রসংগীত শুনেছেন?",
    "চিকিৎসক প্রতিদিন অন্তত ত্রিশ মিনিট হাঁটার পরামর্শ দিয়েছেন।",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="./dataset")
    ap.add_argument("--out", default="./training")
    ap.add_argument("--val-ratio", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-len", type=int, default=5, help="drop clips with < N phoneme chars")
    ap.add_argument("--max-len", type=int, default=510, help="drop clips with > N phoneme chars (PLBERT cap 512)")
    args = ap.parse_args()

    ds = Path(args.dataset); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    # phonemes.csv: filename|ipa
    phon = {}
    for line in (ds / "phonemes.csv").read_text(encoding="utf-8").splitlines()[1:]:
        if "|" in line:
            fn, ipa = line.split("|", 1)
            phon[fn] = ipa

    # metadata.csv: filename|text|speaker
    entries, dropped_len = [], 0
    for line in (ds / "metadata.csv").read_text(encoding="utf-8").splitlines()[1:]:
        p = line.split("|", 2)
        if len(p) != 3:
            continue
        fn, _text, spk = p
        ipa = phon.get(fn, "")
        if not (args.min_len <= len(ipa) <= args.max_len):
            dropped_len += 1
            continue
        if not (ds / "audio" / fn).exists():
            continue
        entries.append((fn, ipa, spk))

    if not entries:
        sys.exit("no valid entries — did format_bangla_dataset.py run?")

    rng = random.Random(args.seed); rng.shuffle(entries)
    n_val = max(1, int(len(entries) * args.val_ratio))
    val, train = entries[:n_val], entries[n_val:]

    # StyleTTS2's meldataset does `int(speaker_id)` unconditionally -> the 3rd field MUST be an
    # integer, not a name like "bn_speaker0" (that crashes every dataloader worker on batch 1).
    # Map speaker names -> contiguous ints; with multispeaker:false every clip is speaker 0.
    speakers = sorted({spk for _, _, spk in entries})
    spk2id = {name: i for i, name in enumerate(speakers)}

    def write(path, rows):
        path.write_text("".join(f"{fn}|{ipa}|{spk2id[spk]}\n" for fn, ipa, spk in rows), encoding="utf-8")

    write(out / "train_list.txt", train)
    write(out / "val_list.txt", val)

    # OOD: phonemize the Bangla OOD sentences (same espeak bn + vocab filter). Keep only lines
    # >=50 chars: meldataset loops `while len(ps) < min_length(50)` sampling OOD -> an all-short
    # OOD file would hang the loader (GPU idle). Our sentences are long, but enforce it anyway.
    from bangla_g2p import get_bangla_g2p
    g2p = get_bangla_g2p()
    ood = []
    for s in OOD_BANGLA:
        try:
            ps = g2p(s)
        except Exception:
            continue
        clean = "".join(c for c in ps if c in VOCAB)
        if len(clean) >= 50:
            ood.append(clean)
    if not ood:
        sys.exit("no OOD line >=50 chars — add longer OOD_BANGLA sentences (meldataset would hang).")
    (out / "OOD_texts.txt").write_text("\n".join(ood) + "\n", encoding="utf-8")

    print(f"train_list.txt : {len(train):,}")
    print(f"val_list.txt   : {len(val):,}")
    print(f"OOD_texts.txt  : {len(ood)} Bangla lines")
    print(f"dropped (len)  : {dropped_len:,}")
    print(f"speakers       : {speakers}")


if __name__ == "__main__":
    main()
