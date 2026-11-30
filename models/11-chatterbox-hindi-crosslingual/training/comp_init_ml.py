"""Letter-built init for a SUB vocabulary from the same language's trained CHAR model (v3/comp_init_v3.py generalised to
any source tokenizer). Rows 0-703 English base; a token in the CHAR vocab copies the CHAR model's trained row; a
multi-character unit whose characters are all in the CHAR vocab gets their mean; else the English centroid.
usage: python comp_init_ml.py <char_adapter_dir> <char_tokenizer.json> <target_tokenizer.json> <out.pt>"""
import sys, json, torch
from safetensors import safe_open
ad, srctok, tgttok, out = sys.argv[1:5]
VS = json.load(open(srctok, encoding="utf-8"))["model"]["vocab"]; VT = json.load(open(tgttok, encoding="utf-8"))["model"]["vocab"]; N = len(VT)
with safe_open("/workspace/_base/pretrained_models/t3_cfg.safetensors", "pt") as f:
    BE, BH = f.get_tensor("text_emb.weight").float(), f.get_tensor("text_head.weight").float()
with safe_open(f"{ad}/adapter_model.safetensors", "pt") as f:
    AE, AH = f.get_tensor("base_model.model.text_emb.weight").float(), f.get_tensor("base_model.model.text_head.weight").float()
E = BE.mean(0).repeat(N, 1); H = BH.mean(0).repeat(N, 1); E[:704] = BE; H[:704] = BH
n = {"copy": 0, "mean": 0, "centroid": 0}
for t, i in VT.items():
    if i < 704: continue
    if t in VS: E[i], H[i] = AE[VS[t]], AH[VS[t]]; n["copy"] += 1
    elif len(t) > 1 and all(c in VS for c in t): ids = [VS[c] for c in t]; E[i], H[i] = AE[ids].mean(0), AH[ids].mean(0); n["mean"] += 1
    else: n["centroid"] += 1
torch.save({"text_emb": E, "text_head": H}, out); print(f"letter-built init ({N} rows) from {ad}: {n} -> {out}")
