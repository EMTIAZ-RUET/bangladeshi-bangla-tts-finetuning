"""Convert Trainer checkpoints (full wrapper state) of one run dir into PEFT adapters. Base model loaded once.
usage (cwd = engine dir whose src/config.py matches the run): python convert.py <run_output_dir> <adapter_out_dir> [step ...]"""
import os, sys, glob
sys.path.insert(0, os.getcwd())
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from src.config import TrainConfig
from src.chatterbox_.tts import ChatterboxTTS
from src.chatterbox_.models.t3.t3 import T3
from src.model import resize_and_load_t3_weights, ChatterboxTrainerWrapper
run, out, only = sys.argv[1], sys.argv[2], set(sys.argv[3:])
cfg = TrainConfig(); base = ChatterboxTTS.from_local(cfg.model_dir, device="cpu")
hp = base.t3.hp; hp.text_tokens_dict_size = cfg.new_vocab_size; hp.use_cache = False
w = ChatterboxTrainerWrapper(get_peft_model(resize_and_load_t3_weights(T3(hp=hp), base.t3.state_dict()), LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
    target_modules=cfg.lora_target_modules, lora_dropout=0.05, bias="none", modules_to_save=cfg.lora_modules_to_save)))
for c in sorted(glob.glob(f"{run}/checkpoint-*"), key=lambda s: int(s.rsplit("-", 1)[1])):
    step = c.rsplit("-", 1)[1]; dst = f"{out}/checkpoint-{step}"
    if (only and step not in only) or os.path.exists(f"{dst}/adapter_model.safetensors") or not os.path.exists(f"{c}/model.safetensors"): continue
    miss, _ = w.load_state_dict(load_file(f"{c}/model.safetensors"), strict=False)
    assert not [m for m in miss if "lora" in m or "modules_to_save" in m], "adapter keys missing"
    os.makedirs(dst, exist_ok=True); w.t3.save_pretrained(dst); print("converted", dst, flush=True)
