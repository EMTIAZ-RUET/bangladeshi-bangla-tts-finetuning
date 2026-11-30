#!/usr/bin/env python3
"""
Extend Chatterbox's multilingual grapheme tokenizer with Bangla + build a Brahmic
warm-start map (Bengali embedding rows initialized from Devanagari/Hindi rows that
already have trained embeddings).
==============================================================================
CRITICAL — tokenizer normalization differs by code path (both handled here by taking a UNION):
  * The gokhaneraslan TOOLKIT loads EnTokenizer, which does NO NFKD/lowercase — it tokenizes
    text AS-STORED. Real Bangla corpora are stored with PRECOMPOSED forms (verified on a 220k
    corpus: য়=267k, ো=167k, ড়=36k, ৌ=6.9k, ঢ়=666). If we only added NFKD *components*, every
    precomposed char would become [UNK] under EnTokenizer. => we MUST add the raw/precomposed
    codepoints the tokenizer will actually see.
  * The upstream resemble-ai MTLTokenizer DOES run NFKD first (ো->ে+া, ড়->ড+়, etc.), so the
    decomposed COMPONENTS must also be present.
  => We collect the UNION of raw + NFKD codepoints from the corpus (+ a canonical floor covering
     BOTH composed and decomposed forms). byte_fallback is null, so any missing codepoint = silent
     [UNK]; the union guarantees coverage regardless of which tokenizer/normalization runs.

Also verified: only text_emb/text_head are vocab-sized; new tokens must get ids >=
old_vocab_size (contiguous) so row-copy stays aligned; set new_vocab_size = len(vocab).

Usage:
    python scripts/extend_tokenizer_bangla.py \
        --tokenizer pretrained_models/tokenizer.json \
        --metadata  MyTTSDataset/metadata.csv \
        --out       pretrained_models/tokenizer.json \
        --map-out   brahmic_init_map.json
"""
import argparse, json, sys, unicodedata
from pathlib import Path

BENGALI_BLOCK = range(0x0980, 0x0A00)

# Canonical floor for modern Bangla — includes BOTH precomposed (raw/EnTokenizer path) AND
# decomposed components (NFKD/MTLTokenizer path), so coverage holds under either tokenizer.
CANONICAL = list(
    "অআইঈউঊঋএঐওঔ"                       # independent vowels
    "কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহ"   # consonants
    "ংঃঁ"                                # anusvara, visarga, candrabindu
    "়"                             # ় nukta (decomposed-form component)
    "ািীুূৃেৈ"  # matra components া ি ী ু ূ ৃ ে ৈ
    "োৌ"                          # ো ৌ  PRECOMPOSED o / au vowel signs (raw form)
    "ৗ"                             # ৗ au length mark (NFKD component of ৌ)
    "ড়ঢ়য়"                       # ড় ঢ় য়  PRECOMPOSED nukta letters (raw form)
    "্"                             # ্ virama
    "ৎ"                             # ৎ khanda ta
    "ৰৱ"                            # Assamese RA / WA variants
    "০১২৩৪৫৬৭৮৯"                          # digits
)

# Validated Bengali->Devanagari warm-start map (component-level). Devanagari targets
# already exist in Chatterbox's vocab (124 Devanagari tokens) -> real trained embeddings.
BENGALI_TO_DEVANAGARI = {
    "অ":"अ","আ":"आ","ই":"इ","ঈ":"ई","উ":"उ","ঊ":"ऊ","ঋ":"ऋ","এ":"ए","ঐ":"ऐ","ও":"ओ","ঔ":"औ",
    "ক":"क","খ":"ख","গ":"ग","ঘ":"घ","ঙ":"ङ","চ":"च","ছ":"छ","জ":"ज","ঝ":"झ","ঞ":"ञ",
    "ট":"ट","ঠ":"ठ","ড":"ड","ঢ":"ढ","ণ":"ण","ত":"त","থ":"थ","দ":"द","ধ":"ध","ন":"न",
    "প":"प","ফ":"फ","ব":"ब","ভ":"भ","ম":"म","য":"य","র":"र","ল":"ल","শ":"श","ষ":"ष","স":"स","হ":"ह",
    "ং":"ं","ঃ":"ः","ঁ":"ँ",
    "়":"़",                    # ় -> ़ nukta (decomposed component)
    "া":"ा","ি":"ि","ী":"ी","ু":"ु",
    "ূ":"ू","ৃ":"ृ","ে":"े","ৈ":"ै",  # matras -> ा ि ी ु ू ृ े ै
    "ো":"ो","ৌ":"ौ",        # PRECOMPOSED o/au signs (U+09CB/09CC) -> Devanagari ो/ौ (in base)
    # PRECOMPOSED nukta letters as SINGLE codepoints (U+09DF/09DC/09DD) -> base Devanagari य/ड/ढ.
    # Use \u escapes: a literal "য়" may be stored as base+nukta (2 cp) and fail to match the
    # single-codepoint form the corpus uses (verified: য়=U+09DF appears 267k× as one codepoint).
    "য়":"य","ড়":"ड","ঢ়":"ढ",
    "্":"्",                    # ্ -> ् virama
    "ৎ":"त",                         # ৎ khanda ta -> त (phonetic; does not follow offset)
    "০":"०","১":"१","২":"२","৩":"३","৪":"४","৫":"५","৬":"६","৭":"७","৮":"८","৯":"९",
    "ৰ":"र","ৱ":"व",                  # Assamese RA/WA variants (appear in some corpora) -> र / व
    # NOTE: U+09D7 (ৗ au length mark) has no Devanagari equivalent -> mean-init.
    # NOTE: archaic Bengali currency/fraction signs (U+09F2..U+09FB, e.g. ৷) carry no speech
    #       value; they are absent from normalized_text. If present in raw text, strip them in
    #       make_ljspeech_bangla (they'd otherwise be data-driven-added and mean-init'd — harmless).
}

# Extra Bengali-block letters beyond the core set (added to the floor so they warm-start even if
# your corpus omits them). Data-driven collection ALSO adds any Bengali-block char it sees, so no
# Bengali codepoint can ever become [UNK] regardless of this list's completeness.
CANONICAL += ["ৰ", "ৱ"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True, help="base grapheme tokenizer.json (from setup.py)")
    ap.add_argument("--metadata", default=None, help="MyTTSDataset/metadata.csv to data-drive the char set (recommended)")
    ap.add_argument("--out", required=True, help="output extended tokenizer.json (can overwrite --tokenizer)")
    ap.add_argument("--map-out", default="brahmic_init_map.json")
    ap.add_argument("--lang-tag", default="[bn]", help="language marker token to add (prepend it to every "
                    "training + inference text). '' to disable. The proven Bengali recipe added [bn]; "
                    "omitting a tag risks 'run-on multilingual' output.")
    args = ap.parse_args()

    d = json.load(open(args.tokenizer, encoding="utf-8"))
    vocab = d["model"]["vocab"]
    base_set = set(vocab.keys())
    base_n = len(vocab)
    print(f"base vocab: {base_n} tokens")

    # collect Bangla chars: canonical floor UNION corpus, in BOTH raw (as-stored; what EnTokenizer
    # sees) AND NFKD forms (what upstream MTLTokenizer sees) -> coverage under either tokenizer.
    chars = set(CANONICAL)
    if args.metadata:
        n_lines = 0
        for line in Path(args.metadata).read_text(encoding="utf-8").splitlines():
            parts = line.split("|")
            text = parts[-1] if parts else ""              # NormText column
            for form in (text, unicodedata.normalize("NFKD", text)):
                for c in form:
                    if ord(c) in BENGALI_BLOCK:
                        chars.add(c)
            n_lines += 1
        print(f"scanned {n_lines:,} transcripts (raw + NFKD) for Bangla codepoints")

    # add only chars not already present, at contiguous ids >= base_n
    to_add = sorted(c for c in chars if c not in base_set)
    nxt = max(vocab.values()) + 1
    added = {}
    for c in to_add:
        vocab[c] = nxt; added[c] = nxt; nxt += 1

    # language tag (e.g. [bn]) — add as an ATOMIC special token so "[bn]…" tokenizes as one token,
    # not '[','b','n',']'. Register in BOTH model.vocab AND added_tokens (special=True), like [START].
    if args.lang_tag and args.lang_tag not in vocab:
        tag_id = nxt; vocab[args.lang_tag] = tag_id; nxt += 1
        d.setdefault("added_tokens", []).append({
            "id": tag_id, "content": args.lang_tag, "single_word": False,
            "lstrip": False, "rstrip": False, "normalized": False, "special": True,
        })
        print(f"added language tag {args.lang_tag!r} as special token id {tag_id} "
              f"(prepend it to every training + inference text)")

    # warm-start map: new_id -> devanagari_id (only where the Devanagari row exists in base vocab).
    # Match on NFKD-normalized keys so precomposed-vs-decomposed source-literal encoding of the map
    # keys (e.g. য় stored as 2 cp) still matches the single-codepoint corpus form.
    norm_map = {unicodedata.normalize("NFKD", k): v for k, v in BENGALI_TO_DEVANAGARI.items()}
    id_map, readable, warm, meanit = {}, {}, 0, []
    for c, new_id in added.items():
        dev = norm_map.get(unicodedata.normalize("NFKD", c))
        if dev is not None and dev in vocab:
            id_map[str(new_id)] = vocab[dev]
            readable[c] = dev
            warm += 1
        else:
            meanit.append(c)

    json.dump(d, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump({"original_vocab_size": base_n, "extended_vocab_size": len(vocab),
               "id_map": id_map, "readable": readable},
              open(args.map_out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    Path("NEW_VOCAB_SIZE.txt").write_text(str(len(vocab)))

    print(f"\nadded {len(added)} Bangla tokens (ids {base_n}..{len(vocab)-1})")
    print(f"warm-started from Devanagari : {warm}")
    print(f"mean-init (no Devanagari eq) : {len(meanit)}  {[unicodedata.name(c,'?') for c in meanit]}")
    print(f"\n*** NEW_VOCAB_SIZE = {len(vocab)}  ->  set new_vocab_size = {len(vocab)} in src/config.py ***")
    print(f"wrote: {args.out}\n       {args.map_out}\n       NEW_VOCAB_SIZE.txt")


if __name__ == "__main__":
    main()
