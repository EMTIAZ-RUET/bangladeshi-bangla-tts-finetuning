#!/usr/bin/env python3
"""
Robust Bangla G2P: misaki espeak (Kokoro's phonemizer) with a phonemizer-EspeakBackend
fallback. Both wrap the SAME espeak-ng `bn` — verified to output only phonemes inside
Kokoro's 178-token vocab. The fallback exists because the misaki/espeakng-loader wrapper
can fail to locate the espeak library/data on some setups; the phonemizer backend (what
our Path-A finetune used) is a drop-in with identical phonemes.

    from bangla_g2p import get_bangla_g2p
    g2p = get_bangla_g2p()          # callable
    phonemes = g2p("আমি বাংলায় কথা বলি।")
"""
import os


def _wire_espeak_library():
    """Best-effort: point phonemizer at a working espeak-ng library + data.
    Tries espeakng-loader (bundled), then a system libespeak-ng. Harmless if it no-ops."""
    try:
        import espeakng_loader
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        os.environ.setdefault("ESPEAK_DATA_PATH", espeakng_loader.get_data_path())
        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        try:
            EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        except Exception:
            pass
    except Exception:
        pass


def get_bangla_g2p():
    """Return a callable: text -> phoneme string (IPA), using espeak-ng Bangla."""
    # 1) preferred: misaki EspeakG2P (exactly what Kokoro uses at inference)
    try:
        from misaki import espeak
        g = espeak.EspeakG2P(language="bn")
        g("অ")  # smoke test — raises here if the library/data isn't loadable
        def _misaki(text):
            ps, _ = g(text)
            return ps
        return _misaki
    except Exception as e:
        print(f"[bangla_g2p] misaki EspeakG2P unavailable ({e}); using phonemizer fallback")

    # 2) fallback: phonemizer EspeakBackend (Path-A method; same espeak-ng bn)
    _wire_espeak_library()
    import phonemizer
    from phonemizer.separator import Separator
    be = phonemizer.backend.EspeakBackend(
        language="bn", preserve_punctuation=True, with_stress=True,
        language_switch="remove-flags",
    )
    sep = Separator(phone="", word=" ", syllable="")
    def _phonemizer(text):
        return be.phonemize([text], separator=sep, strip=True)[0]
    return _phonemizer


if __name__ == "__main__":
    g2p = get_bangla_g2p()
    for t in ["আমি বাংলায় কথা বলি।", "ধন্যবাদ, আবার দেখা হবে।"]:
        print(t, "->", g2p(t))
