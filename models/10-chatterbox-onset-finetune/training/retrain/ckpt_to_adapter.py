# Convert an HF-Trainer checkpoint (model.safetensors = full wrapper state dict of the
# PeftModel-wrapped T3) into a clean PEFT adapter dir loadable by PeftModel.from_pretrained.
# Usage: python3 ckpt_to_adapter.py <checkpoint_dir> <out_adapter_dir>
import sys, os
sys.path.insert(0, "/workspace/chatterbox-finetuning"); os.chdir("/workspace/chatterbox-finetuning")
import torch
from safetensors.torch import load_file
from peft import LoraConfig, get_peft_model
from src.config import TrainConfig
from src.chatterbox_.tts import ChatterboxTTS
from src.chatterbox_.models.t3.t3 import T3
from src.model import resize_and_load_t3_weights, ChatterboxTrainerWrapper

CKPT = sys.argv[1]; OUT = sys.argv[2]
cfg = TrainConfig()
base = ChatterboxTTS.from_local(cfg.model_dir, device="cpu")
ps = base.t3.state_dict(); hp = base.t3.hp; hp.text_tokens_dict_size = cfg.new_vocab_size
if hasattr(hp, "use_cache"): hp.use_cache = False
nt = T3(hp=hp); nt = resize_and_load_t3_weights(nt, ps)
peft_config = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                         target_modules=cfg.lora_target_modules, lora_dropout=0.05,
                         bias="none", modules_to_save=cfg.lora_modules_to_save)
nt = get_peft_model(nt, peft_config)
base.t3 = nt
wrapper = ChatterboxTrainerWrapper(base.t3)
sd = load_file(os.path.join(CKPT, "model.safetensors"))
missing, unexpected = wrapper.load_state_dict(sd, strict=False)
print("missing", len(missing), "unexpected", len(unexpected))
# sanity: LoRA + embedding keys must have loaded
assert not [m for m in missing if "lora" in m or "modules_to_save" in m], "LoRA/emb keys missing!"
os.makedirs(OUT, exist_ok=True)
wrapper.t3.save_pretrained(OUT)
print("SAVED adapter ->", OUT); print(os.listdir(OUT))
