#!/usr/bin/env python3
"""
Brahmic warm-start for Chatterbox Bangla fine-tuning.
=====================================================
The community research is unanimous: the difference between a WORKING Bangla
finetune and "autoencoder collapse" (model ignores text, re-reads the reference
clip) is EMBEDDING INIT. The toolkit's default is mean-init (safe but weak). This
overwrites the new Bengali rows with their phonetically-equivalent Devanagari rows
(which already carry trained embeddings) — the exact trick behind the only working
public Bengali Chatterbox model.

Call it in train.py IMMEDIATELY AFTER `resize_and_load_t3_weights(...)` and BEFORE
LoRA wrapping / freezing:

    new_t3_model = resize_and_load_t3_weights(new_t3_model, pretrained_t3_state_dict)
    from bangla_warmstart import apply_brahmic_warmstart          # <-- add
    apply_brahmic_warmstart(new_t3_model, "brahmic_init_map.json")  # <-- add
"""
import json
import torch


def apply_brahmic_warmstart(t3_model, map_path="brahmic_init_map.json"):
    m = json.load(open(map_path, encoding="utf-8"))
    id_map = m["id_map"]                       # {"<new_id>": <devanagari_id>}
    emb = t3_model.text_emb.weight.data        # [vocab, dim]
    head = t3_model.text_head.weight.data      # [vocab, hidden]
    n = 0
    with torch.no_grad():
        for new_id, dev_id in id_map.items():
            i, j = int(new_id), int(dev_id)
            emb[i].copy_(emb[j])
            head[i].copy_(head[j])
            n += 1
    print(f"[warm-start] copied {n} Bengali rows from Devanagari equivalents "
          f"(vocab {m['original_vocab_size']}->{m['extended_vocab_size']}); "
          f"unmapped new rows keep mean-init.")
    return t3_model


def install_embedding_grad_mask(module_holder, original_vocab_size):
    """OPTIONAL — gradient masking to PRESERVE the base languages (needed only for CODE-SWITCHED
    data, e.g. Bangla text embedding English words). Freezes gradients on the original embedding
    rows [0:original_vocab_size] so ONLY the new Bangla rows update — the "no catastrophic
    forgetting" method from the indic-lora work. NOT needed for pure-Bangla data (our tier_a corpus
    has no Latin), where fully training the embedding is fine.

    ⚠️ PEFT CAVEAT: with LoRA `modules_to_save=["text_emb","text_head"]`, PEFT deep-copies each
    module into a `ModulesToSaveWrapper` and trains the COPY — a hook on the original weight fires
    on nothing (deepcopy drops tensor hooks) and does NOT protect the base rows. So this must be
    called AFTER get_peft_model, on the ACTIVE trainable copy, e.g.:
        w = t3.base_model.model.text_emb.modules_to_save["default"].weight   # PEFT active copy
        w.register_hook(lambda g: _zero_base(g, original_vocab_size))
    For a FULL fine-tune (is_lora=False) the plain path below (hook on t3.text_emb.weight) is correct.
    `module_holder` = the object that exposes `.text_emb`/`.text_head` at your chosen point.
    """
    def _mask(grad):
        grad = grad.clone(); grad[:original_vocab_size] = 0; return grad
    def _resolve(name):
        m = getattr(module_holder, name)
        # if PEFT-wrapped, grab the active trainable copy
        if hasattr(m, "modules_to_save"):
            return m.modules_to_save[getattr(m, "active_adapter", "default")].weight
        return m.weight
    _resolve("text_emb").register_hook(_mask)
    _resolve("text_head").register_hook(_mask)
    print(f"[grad-mask] froze embedding/head rows [0:{original_vocab_size}] — only new rows update.")
    return module_holder
