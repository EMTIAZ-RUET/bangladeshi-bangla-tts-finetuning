"""Drop-in src/config.py for gokhaneraslan/chatterbox-finetuning: Chatterbox Bangla LoRA with the
4,246-token tokenizer.

Every value except the vocabulary reproduces the run that produced the released 2,530-token model
(HF EMTIAZZ/bangladeshi-bangla-tts-training-checkpoints chatterbox-cloning-ckpts/checkpoint-14385, trainer_state.json):
LR 8e-5 with linear decay and no warmup, 3 epochs, batch 4 x grad-accum 2 (4,795 steps/epoch, 14,385 total),
LoRA r=96 / alpha=192 on attention + MLP, text_emb/text_head fully trained, S3Gen + voice encoder frozen,
English Chatterbox T3 base resized with centroid mean-init (resize_and_load_t3_weights).
The only intended difference is the tokenizer, which makes this a clean tokenizer comparison.
"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class TrainConfig:
    # --- Paths ---
    model_dir: str = "./pretrained_models"
    csv_path: str = "./MyTTSDataset/metadata.csv"       # ID|RawText|NormText (NormText starts with "[bn]")
    metadata_path: str = "./metadata.json"
    wav_dir: str = "./MyTTSDataset/wavs"
    preprocessed_dir = "./MyTTSDataset/preprocess_4246"   # shared, read-only  # text tokens are baked in here -> never reuse a 2,530 cache
    output_dir: str = "./chatterbox_output_onset"

    # Inference callback disabled, as in the released run (it OOMed around step 5000).
    is_inference = False
    inference_prompt_path: str = "./speaker_reference/heldout_bangla.wav"
    inference_test_text: str = "[bn]আজকের আবহাওয়া খুব সুন্দর, চলুন বাইরে ঘুরতে যাই।"

    # --- Dataset format ---
    ljspeech = True
    json_format = False
    preprocess = False

    # --- Model ---
    is_turbo: bool = False
    is_lora: bool = True
    lora_r: int = 96
    lora_alpha: int = 192
    turbo_lora_target_modules: List[str] = field(default_factory=lambda: ["c_attn", "c_proj", "c_fc", "spkr_enc"])
    lora_target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    lora_modules_to_save: List[str] = field(default_factory=lambda: ["text_emb", "text_head"])

    # --- Vocabulary: the 4,246-token tokenizer (ACL-Paper/stage1_extended_4246, md5 279be7d7) ---
    new_vocab_size: int = 4246

    # --- Hyperparameters (identical to the released run) ---
    batch_size: int = 4
    grad_accum: int = 2
    learning_rate: float = 2e-5      # gentle continuation (the 2,530 onset fix used 2e-5)
    warmup_steps: int = 0
    num_epochs: int = 1
    max_steps: int = 1500           # onset continuation length; checkpoints every 300
    seed: int = 42

    save_steps: int = 300
    save_total_limit: int = 999     # keep every checkpoint (the released run's best was step 14000)
    dataloader_num_workers: int = 8

    # --- Constraints (Chatterbox T3Config) ---
    start_text_token = 255
    stop_text_token = 0
    max_text_len: int = 256
    max_speech_len: int = 850
    prompt_duration: float = 3.0
