"""Checkpoint shipper for the 4,246 run (runs next to train.py on the pod).

Every 2 minutes, for each finished checkpoint-N (trainer_state.json present, and not the one still being written):
  1. convert model.safetensors (full wrapper state of the PEFT-wrapped T3) into a clean PEFT adapter
     (same procedure as onset_retrain_code/ckpt_to_adapter.py, but the base model is loaded once),
  2. upload adapter_model.safetensors + adapter_config.json + trainer_state.json to the PRIVATE repo
     EMTIAZZ/bangladeshi-bangla-tts-training-checkpoints under chatterbox-4246-ckpts/checkpoint-N/,
  3. delete the heavy files (model.safetensors, optimizer.pt) from every checkpoint except the newest,
     which stays complete so get_last_checkpoint() can resume.
When training ends it ships new_lang_adapter/ as chatterbox-4246-ckpts/final/ and writes /workspace/UPLOAD_FINAL_OK.
"""
import os, sys, time, glob, json, shutil, subprocess
TOOL = "/workspace/chatterbox-finetuning"; sys.path.insert(0, TOOL); os.chdir(TOOL)
from huggingface_hub import HfApi
api = HfApi(token=open("/workspace/.hf_token").read().strip())
REPO, PFX = "EMTIAZZ/bangladeshi-bangla-tts-training-checkpoints", "chatterbox-4246-ckpts"
from src.config import TrainConfig
cfg = TrainConfig(); OUT = os.path.join(TOOL, cfg.output_dir)
STAGE = "/workspace/adapters_4246"; os.makedirs(STAGE, exist_ok=True)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

_wrapper = None
def wrapper():
    global _wrapper
    if _wrapper is None:
        from peft import LoraConfig, get_peft_model
        from src.chatterbox_.tts import ChatterboxTTS
        from src.chatterbox_.models.t3.t3 import T3
        from src.model import resize_and_load_t3_weights, ChatterboxTrainerWrapper
        base = ChatterboxTTS.from_local(cfg.model_dir, device="cpu")
        hp = base.t3.hp; hp.text_tokens_dict_size = cfg.new_vocab_size
        if hasattr(hp, "use_cache"): hp.use_cache = False
        nt = resize_and_load_t3_weights(T3(hp=hp), base.t3.state_dict())
        nt = get_peft_model(nt, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, target_modules=cfg.lora_target_modules,
                                           lora_dropout=0.05, bias="none", modules_to_save=cfg.lora_modules_to_save))
        _wrapper = ChatterboxTrainerWrapper(nt); del base
    return _wrapper

def to_adapter(ckpt, dst):
    from safetensors.torch import load_file
    w = wrapper(); missing, unexpected = w.load_state_dict(load_file(os.path.join(ckpt, "model.safetensors")), strict=False)
    bad = [m for m in missing if "lora" in m or "modules_to_save" in m]
    if bad: raise RuntimeError(f"LoRA/embedding keys missing: {bad[:3]}")
    os.makedirs(dst, exist_ok=True); w.t3.save_pretrained(dst)

def push(src_dir, name, state=None):
    for f in ("adapter_model.safetensors", "adapter_config.json"):
        api.upload_file(path_or_fileobj=os.path.join(src_dir, f), path_in_repo=f"{PFX}/{name}/{f}", repo_id=REPO,
                        commit_message=f"4246 {name} {f}")
    if state and os.path.exists(state):
        api.upload_file(path_or_fileobj=state, path_in_repo=f"{PFX}/{name}/trainer_state.json", repo_id=REPO,
                        commit_message=f"4246 {name} trainer_state")
    log("uploaded", name)

done = set(json.load(open(f"{STAGE}/done.json"))) if os.path.exists(f"{STAGE}/done.json") else set()
while True:
    ckpts = sorted(glob.glob(f"{OUT}/checkpoint-*"), key=lambda s: int(s.rsplit("-", 1)[1]))
    complete = [c for c in ckpts if os.path.exists(os.path.join(c, "trainer_state.json"))]
    for c in complete[:-1] if len(complete) > 1 else []:          # never touch the newest one
        n = os.path.basename(c)
        if n not in done and os.path.exists(os.path.join(c, "model.safetensors")):
            try:
                to_adapter(c, f"{STAGE}/{n}"); push(f"{STAGE}/{n}", n, os.path.join(c, "trainer_state.json"))
                done.add(n); json.dump(sorted(done), open(f"{STAGE}/done.json", "w"))
            except Exception as e:
                log("error", n, repr(e)); continue
        if n in done:
            for f in ("model.safetensors", "optimizer.pt"):
                p = os.path.join(c, f)
                if os.path.exists(p): os.remove(p)
    alive = subprocess.run("ps -eo cmd | grep -c '[p]ython train.py'", shell=True, capture_output=True, text=True).stdout.strip()
    fin = os.path.join(OUT, "new_lang_adapter")
    if alive == "0" and os.path.exists(os.path.join(fin, "adapter_model.safetensors")) and "final" not in done:
        if complete:                                                # ship the newest checkpoint too
            n = os.path.basename(complete[-1])
            if n not in done and os.path.exists(os.path.join(complete[-1], "model.safetensors")):
                to_adapter(complete[-1], f"{STAGE}/{n}"); push(f"{STAGE}/{n}", n, os.path.join(complete[-1], "trainer_state.json")); done.add(n)
        push(fin, "final", os.path.join(complete[-1], "trainer_state.json") if complete else None); done.add("final")
        json.dump(sorted(done), open(f"{STAGE}/done.json", "w")); open("/workspace/UPLOAD_FINAL_OK", "w").write("ok")
        log("all uploaded"); break
    if alive == "0" and not os.path.exists(os.path.join(fin, "adapter_model.safetensors")):
        log("train.py is not running and there is no final adapter (crash?) - waiting"); time.sleep(600)
    time.sleep(120)
