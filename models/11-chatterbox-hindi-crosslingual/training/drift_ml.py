"""PROTOCOL_ML.md M3: Spearman rho(log training frequency, embedding drift) over the SUB2000 units (rows added after the
CHAR vocabulary). Drift = L2 distance from the letter-built init (init_sub2000.pt) to the trained final adapter's row.
Frequency = occurrences in the SUB2000 training text tokens (pre_sub2000). usage: python drift_ml.py <lang>"""
import sys, json, glob, math, collections, torch
from safetensors import safe_open
from scipy.stats import spearmanr
L = sys.argv[1]; X = sys.argv[2] if len(sys.argv) > 2 else ""; R = f"/workspace/ml/{L}"; V4 = "/workspace/k4246/v4"
V = json.load(open(f"{V4}/ml/{L}/tok_sub2000.json", encoding="utf-8"))["model"]["vocab"]
CHARN = len(json.load(open(f"{V4}/ml/{L}/tok_char.json", encoding="utf-8"))["model"]["vocab"])
init = torch.load(f"{R}/init_sub2000{X}.pt")["text_emb"]
with safe_open(f"{R}/adapter_sub2000{X}/adapter_model.safetensors", "pt") as f: E = f.get_tensor("base_model.model.text_emb.weight").float()
cnt = collections.Counter()
for p in glob.glob(f"{R}/pre_sub2000/*.pt"): cnt.update(torch.load(p)["text_tokens"].tolist())
rows = sorted(i for t, i in V.items() if i >= CHARN)
drift = [float((E[i] - init[i]).norm()) for i in rows]; freq = [cnt[i] for i in rows]
rho = spearmanr([math.log1p(f) for f in freq], drift).correlation
bins = {}
for lo, hi in [(0, 0), (1, 9), (10, 99), (100, 999), (1000, 10**9)]:
    s = [d for d, f in zip(drift, freq) if lo <= f <= hi]
    bins[f"{lo}-{hi}"] = {"n": len(s), "mean_drift": round(sum(s) / len(s), 4) if s else None}
out = {"lang": L, "n_units": len(rows), "rho_logfreq_drift": round(rho, 3), "never_seen": sum(f == 0 for f in freq),
       "seen_lt100": sum(f < 100 for f in freq), "by_freq": bins}
json.dump(out, open(f"{R}/drift{X}.json", "w"), indent=1); print(out)
