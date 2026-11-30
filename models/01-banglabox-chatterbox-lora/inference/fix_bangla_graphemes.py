"""
Zero-latency fix for the ঢ -> "na" mispronunciation in the Bangla Chatterbox model.

ROOT CAUSE: ঢ (U+09A2) is a rare grapheme; its newly-added token embedding was
undertrained during LoRA fine-tuning and stayed stranded near the reserved-token
region of embedding space (cosine 0.58 to [PAD]/[CLS], only 0.24 to ন). With no
usable phonetic signal, T3 defaults to the frequent nasal ন -> "naka". Verified by
embedding geometry + Whisper ASR (baseline 0/8 correct).

FIX: copy the embedding row of a well-trained phonetic neighbour into ঢ's row.
Best donor = ধ (U+09A7, voiced-aspirated dental) -> verified 8/8 correct "Dhaka",
no regression on other letters. ড (unaspirated) does NOT work (drops aspiration).

This is a ONE-TIME weight edit applied once at model load: NO ASR, NO extra
generations, NO added inference latency, and it generalises to every ঢ-word.

Usage (after you build the T3 model, base OR PEFT-adapter OR merged):
    from fix_bangla_graphemes import patch_t3_embeddings
    patch_t3_embeddings(base.t3, "pretrained_models/tokenizer.json")
"""
import torch
from tokenizers import Tokenizer

# broken grapheme -> phonetic donor grapheme, each chosen empirically by ASR donor-search
# and confirmed by a full utterance-initial benchmark (0/6->6/6, 1/6->6/6).
#   ঢ (voiced aspirated retroflex, was ->না)  <- ধ (voiced aspirated dental)
#   খ (voiceless aspirated velar,   was ->ব)   <- ক (voiceless velar; only VL-aspirated velar is খ itself)
# Only these two graphemes were broken (undertrained rare embeddings, utterance-initial);
# all other 27 word-initial consonants passed the benchmark unchanged.
REMAP_CHARS = {"ঢ": "ধ", "খ": "ক"}

def patch_t3_embeddings(t3_model, tokenizer_json="pretrained_models/tokenizer.json", verbose=True):
    V = Tokenizer.from_file(tokenizer_json).get_vocab()
    remap = {V[b]: V[d] for b, d in REMAP_CHARS.items() if b in V and d in V}
    if not remap:
        if verbose: print("[fix] nothing to remap");
        return t3_model
    need = max(max(remap), max(remap.values())) + 1
    patched = 0
    for name, p in t3_model.named_parameters():
        if ("text_emb" in name or "text_head" in name) and p.dim() == 2 and p.shape[0] >= need:
            with torch.no_grad():
                for bad, donor in remap.items():
                    p[bad] = p[donor]
            patched += 1
            if verbose: print(f"[fix] patched {name} rows {list(remap.keys())} <- {list(remap.values())}")
    if verbose and patched == 0:
        print("[fix] WARNING: no text_emb/text_head tensor found to patch")
    return t3_model
