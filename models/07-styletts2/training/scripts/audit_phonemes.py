#!/usr/bin/env python3
"""
Audit the IPA phonemes in your prepared filelists against StyleTTS 2's default symbol table.

WHY THIS MATTERS
----------------
StyleTTS 2 maps each phoneme character to an integer using a FIXED symbol list in
`models.py` / `text_utils.py` (the `symbols` / `TextCleaner` dictionary). Any character NOT in
that list is silently dropped at training time. The default list is tuned for ENGLISH espeak IPA,
so Bangla-specific phonemes (e.g. retroflex / aspirated / nasalized symbols) can vanish — which
quietly corrupts your training text and caps quality.

This script:
  1. collects every character that appears in the phoneme field of your *_list.txt files,
  2. reports which ones are MISSING from the StyleTTS 2 default symbol set,
  3. prints the exact n_token you must set in the config, and an extended symbol string
     you can paste into StyleTTS2's text_utils to cover Bangla.

Usage:
    python scripts/audit_phonemes.py Data/train_list.txt Data/val_list.txt
"""
import sys
from collections import Counter

# --- StyleTTS 2 default symbol table (from yl4579/StyleTTS2 text_utils.py) ----------------- #
_pad = "$"
_punctuation = ';:,.!?¡¿—…"«»“” '
_letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_letters_ipa = (
    "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺ"
    "ɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"
)
DEFAULT_SYMBOLS = [_pad] + list(_punctuation) + list(_letters) + list(_letters_ipa)
DEFAULT_SET = set(DEFAULT_SYMBOLS)


def main():
    paths = sys.argv[1:]
    if not paths:
        sys.exit("usage: python scripts/audit_phonemes.py <list1.txt> [<list2.txt> ...]")

    counter = Counter()
    n_lines = 0
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                parts = ln.rstrip("\n").split("|")
                if len(parts) < 2:
                    continue
                n_lines += 1
                counter.update(parts[1])  # phoneme field

    found = set(counter)
    missing = sorted(found - DEFAULT_SET)

    print(f"scanned {n_lines} lines across {len(paths)} file(s)")
    print(f"distinct phoneme chars used: {len(found)}")
    print(f"default StyleTTS2 symbols:   {len(DEFAULT_SYMBOLS)}  (default n_token)")
    print("-" * 60)

    if not missing:
        print("✅ No missing symbols. Set  n_token: %d  (the default) in the config." % len(DEFAULT_SYMBOLS))
        return

    print(f"⚠️  {len(missing)} phoneme char(s) are MISSING from the default table and will be")
    print("    DROPPED during training unless you extend the symbol list:\n")
    for ch in missing:
        u = f"U+{ord(ch):04X}"
        print(f"    {ch!r:>8}  {u:>8}   x{counter[ch]}")

    extended = DEFAULT_SYMBOLS + missing
    print("\n" + "=" * 60)
    print(f"ACTION 1 — set this in configs/config_bangla_ft.yml:\n    n_token: {len(extended)}")
    print("\nACTION 2 — in StyleTTS2/text_utils.py, append the missing chars to the IPA letters,")
    print("           e.g. add this string to `_letters_ipa` (order does not matter, but keep it")
    print("           STABLE once you start training):\n")
    print('    _letters_ipa += "' + "".join(missing) + '"')
    print("\n(If you change the symbol table or n_token AFTER training starts, you must restart.)")


if __name__ == "__main__":
    main()
