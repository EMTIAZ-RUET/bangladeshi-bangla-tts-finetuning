"""Compositional (Fast-Vocabulary-Transfer-style) init for the 4,246 vocabulary from a TRAINED 2,530 character model.
Rows 0-703: English base (as resize does). For every other 4,246 token: if it exists in the 2,530 vocab -> copy that
model's trained row; else if all its characters exist -> mean of their trained rows; else -> centroid (resize default).
Applied to text_emb and text_head. Mode "copy" (ablation) skips the char-mean step: multi-character units stay at the centroid.
usage: python comp_init_build.py <2530_adapter_dir> <out.pt> [comp|copy]"""
import sys, json, torch
from safetensors import safe_open
ad, out = sys.argv[1], sys.argv[2]; mode = sys.argv[3] if len(sys.argv) > 3 else "comp"
assert mode in ("comp", "copy"), mode
V46 = json.load(open("/workspace/k4246/tokenizer_4246.json", encoding="utf-8"))["model"]["vocab"]
V25 = json.load(open("/workspace/_rel/pretrained_models/tokenizer.json", encoding="utf-8"))["model"]["vocab"]
with safe_open("/workspace/_base/pretrained_models/t3_cfg.safetensors", "pt") as f:
    BE, BH = f.get_tensor("text_emb.weight").float(), f.get_tensor("text_head.weight").float()
with safe_open(f"{ad}/adapter_model.safetensors", "pt") as f:
    AE, AH = f.get_tensor("base_model.model.text_emb.weight").float(), f.get_tensor("base_model.model.text_head.weight").float()
E = BE.mean(0).repeat(4246, 1); H = BH.mean(0).repeat(4246, 1); E[:704] = BE; H[:704] = BH
n_copy = n_mean = n_cent = 0
for t, i in V46.items():
    if i < 704: continue
    if t in V25:
        E[i], H[i] = AE[V25[t]], AH[V25[t]]; n_copy += 1
    elif mode == "comp" and len(t) > 1 and all(c in V25 for c in t):
        ids = [V25[c] for c in t]; E[i], H[i] = AE[ids].mean(0), AH[ids].mean(0); n_mean += 1
    else: n_cent += 1
torch.save({"text_emb": E, "text_head": H}, out)
print(f"{mode} init from {ad}: copied {n_copy}, char-mean {n_mean}, centroid {n_cent} -> {out}")
