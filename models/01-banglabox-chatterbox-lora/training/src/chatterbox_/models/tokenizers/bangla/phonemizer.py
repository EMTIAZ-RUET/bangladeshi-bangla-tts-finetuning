"""
Bengali (Bangla) text normalizer for Chatterbox TTS.

Adapted from an internal Bengali-TTS finetuning codebase (repository withheld for anonymity).

This module handles:
- English digit to Bengali digit conversion
- Bengali numeral to word conversion
- Unicode normalization for Bengali text
- Attribution/honorific expansion
- Sentence splitting on Bengali dari (।)
- Whitespace cleanup
"""

import re
import logging

logger = logging.getLogger(__name__)

# Optional dependencies - gracefully handle missing packages
_bangla = None
_numerize = None
_bnorm = None


def _init_bangla():
    """Lazy-load Bengali text processing dependencies."""
    global _bangla, _numerize, _bnorm

    if _bangla is None:
        try:
            import bangla
            _bangla = bangla
        except ImportError:
            logger.warning("'bangla' package not installed. Install with: pip install bangla")

    if _numerize is None:
        try:
            from bnnumerizer import numerize
            _numerize = numerize
        except ImportError:
            logger.warning("'bnnumerizer' package not installed. Install with: pip install bnnumerizer")

    if _bnorm is None:
        try:
            from bnunicodenormalizer import Normalizer
            _bnorm = Normalizer()
        except ImportError:
            logger.warning("'bnunicodenormalizer' package not installed. Install with: pip install bnunicodenormalizer")


# Religious/cultural honorific abbreviation expansions (Stage 2 normalization).
# Hand-curated abbreviations absent from open Bangla normalization toolchains.
attribution_dict = {
    "সাঃ":     "সাল্লাল্লাহু আলাইহি ওয়া সাল্লাম",
    "রাঃ":     "রাদিআল্লাহু আনহু",
    "রহঃ":     "রাহিমাহুল্লাহ",
    "হাঃ":     "হাফিজাহুল্লাহ",
    "মাঃ":     "মাদ্দাজিল্লুহু",
    "দাঃ বাঃ": "দামাত বারাকাতুহুম",
    "আঃ":      "আলাইহিস সালাম",
    "জিঃ":     "জিল্লুল্লাহ",
    "কুঃ সিঃ": "কুদ্দিসা সিরুহু",
    "আলঃ":     "আলাইহিমুস সালাম",
    "রাযিঃ":   "রাযিআল্লাহু আনহু",
    "মুহঃ":    "মুহতারাম",
}


def normalize(sen):
    """Normalize Bengali text using bnunicodenormalizer."""
    _init_bangla()
    if _bnorm is None:
        return sen

    words = []
    for word in sen.split():
        result = _bnorm(word)
        normalized = result.get("normalized") if isinstance(result, dict) else result
        if normalized:
            words.append(normalized)
    return " ".join(words)


def expand_full_attribution(text):
    """Expand Islamic honorific abbreviations to full forms."""
    for word, attr in attribution_dict.items():
        if word in text:
            text = text.replace(word, normalize(attr))
    return text


def collapse_whitespace(text):
    """Collapse multiple whitespace characters into a single space."""
    return re.sub(r"\s+", " ", text)


def bangla_text_to_phonemes(text: str) -> str:
    """
    Full Bengali text normalization pipeline.

    Steps:
    1. Convert English digits to Bengali digits
    2. Convert Bengali numerals to Bengali words
    3. Unicode normalization per word
    4. Expand abbreviations/honorifics
    5. Split on sentence enders and rejoin with dari (।)
    6. Collapse whitespace
    """
    _init_bangla()

    # Step 1: English numbers to Bengali conversion
    if _bangla is not None:
        res = re.search("[0-9]", text)
        if res is not None:
            text = _bangla.convert_english_digit_to_bangla_digit(text)

    # Step 2: Replace ':' between Bengali numbers with ' এর '
    pattern = r"[০১২৩৪৫৬৭৮৯]:[০১২৩৪৫৬৭৮৯]"
    matches = re.findall(pattern, text)
    for m in matches:
        r = m.replace(":", " এর ")
        text = text.replace(m, r)

    # Step 3: Numerize (convert Bengali numerals to words)
    if _numerize is not None:
        try:
            text = _numerize(text)
        except Exception as e:
            logger.warning(f"Bengali numerization failed: {e}")

    # Step 4: Split on sentence enders and normalize each sentence
    sentence_enders = re.compile("[।!?]")
    sentences = sentence_enders.split(str(text.strip()))

    data = ""
    for sent in sentences:
        res = re.sub(r"\n", "", sent)
        res = normalize(res)
        res = expand_full_attribution(res)
        res = collapse_whitespace(res)
        if res.strip():
            res += "।"
            data += res

    return data.strip() if data.strip() else text.strip()
