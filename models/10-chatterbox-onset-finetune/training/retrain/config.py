"""
Drop-in replacement for gokhaneraslan/chatterbox-finetuning `src/config.py`, tuned for
Bangla and encoding every verified best-practice from the research (see PROCESS.md).

setup_pod.sh copies this to  <toolkit>/src/config.py  and injects new_vocab_size from
NEW_VOCAB_SIZE.txt (written by extend_tokenizer_bangla.py).
"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class TrainConfig:
    # --- Paths ---
    model_dir: str = "./pretrained_models"
    csv_path: str = "./MyTTSDataset/metadata.csv"      # ID|RawText|NormText
    wav_dir: str = "./MyTTSDataset/wavs"
    preprocessed_dir = "./MyTTSDataset/preprocess_ft2"
    output_dir: str = "./chatterbox_onset2"

    # --- Inference callback (CRITICAL): loss is a poor signal (~flat), judge by EAR. ---
    # Use an UNSEEN reference speaker — a training speaker gives misleadingly good samples.
    # MUST prepend "[bn]" here: every training NormText carries it, so an untagged callback text
    # is synthesized OFF-DISTRIBUTION and misrepresents quality. NOTE: the callback hardcodes
    # cfg_weight=0.5 (not config-controllable) — for cross-lingual Bangla that bleeds the reference
    # accent, so treat callback WAVs as a FLOOR and run the real collapse-probe via inference.py
    # with cfg_weight=0.0 + "[bn]" prepended.
    is_inference = False
    inference_prompt_path: str = "./speaker_reference/heldout_bangla.wav"
    inference_test_text: str = "[bn]আজকের আবহাওয়া খুব সুন্দর, চলুন বাইরে ঘুরতে যাই।"

    # --- Dataset format ---
    ljspeech = True
    json_format = False
    preprocess = False

    # --- Model: STANDARD (grapheme), NOT Turbo. Confirmed: Turbo's GPT-2 BPE shatters
    #     non-Latin scripts -> gibberish. Standard grapheme learns Bangla cleanly. ---
    is_turbo: bool = False

    # --- Strategy ---
    # LoRA prevents catastrophic forgetting + the "autoencoder collapse" failure mode. The proven
    # Bengali recipe used r=32 — but on only ~15h. With ~245h (25x the toolkit's LoRA threshold),
    # r=32 under-parameterizes a brand-new script, so we raise rank AND add the MLP modules.
    # For MAX Bangla quality you may instead do a FULL T3 finetune: set is_lora=False (LR auto -> 1e-5,
    # ~1-2 epochs on this much data). Full-FT gives the most capacity but risks overfit/forgetting;
    # LoRA at this rank is the safer default. Judge by the inference callback either way.
    is_lora: bool = True

    lora_r: int = 96            # raised from the 15h-recipe's 32 for our 245h (toolkit default is 128)
    lora_alpha: int = 192
    turbo_lora_target_modules: List[str] = field(default_factory=lambda: ["c_attn", "c_proj", "c_fc", "spkr_enc"])
    # attention + MLP on the T3 Llama backbone (MLP added per consensus for NEW languages):
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    # fully train the extended embedding + head so new Bangla rows learn (warm-started first).
    # This corpus is PURE Bangla (no Latin/English in normalized_text), so full-embedding training
    # is safe. If you add code-switched (Bangla+English) data, use gradient masking instead
    # (see bangla_warmstart.install_embedding_grad_mask) to protect the English rows.
    lora_modules_to_save: List[str] = field(default_factory=lambda: ["text_emb", "text_head"])

    # --- Vocabulary --- (INJECTED by setup from NEW_VOCAB_SIZE.txt after tokenizer extension)
    # For the tier_a corpus this is 2530 (2454 base + 75 Bangla graphemes + 1 [bn] tag).
    # extend_tokenizer_bangla.py prints the real value; setup asserts it == len(tokenizer.json vocab).
    new_vocab_size: int = 2530

    # --- Hyperparameters ---
    batch_size: int = 4          # A100 80GB. Reduce + raise grad_accum if OOM. 12GB -> 4.
    grad_accum: int = 2
    learning_rate: float = 2e-5 if is_lora else 1e-5   # onset-fix continue-train: gentler than the 6e-5 that regressed (FT1/FT2)
    num_epochs: int = 1 if is_lora else 1   # onset-aug continue from ckpt-14000; STOP EARLY by benchmark

    save_steps: int = 300          # checkpoint often; pick best by benchmark BEFORE overfit/EOS-collapse
    save_total_limit: int = 2
    dataloader_num_workers: int = 8

    # --- Constraints (verified against resemble-ai/chatterbox T3Config) ---
    start_text_token = 255
    stop_text_token = 0
    max_text_len: int = 256
    max_speech_len: int = 850
    prompt_duration: float = 3.0
