import os
import random
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from src.utils import setup_logger


logger = setup_logger(__name__)


# --- ONSET-FIX AUGMENTATION KNOBS (cross-clip prompt) ---
# Motivation: training only ever conditions on the FIRST 3s of the SAME clip (or
# 20% full dropout), so the model learns to *continue* a clip. At inference the
# prompt is a FOREIGN reference voice and the model must *start* content cold ->
# train/inference mismatch = utterance-onset garble. Fix: with prob P_FOREIGN,
# condition on a DIFFERENT clip's prompt from the SAME speaker and UNMASK the
# content onset (prompt_len=1) so the model actually learns a stable cold start.
P_DROPOUT = 0.20      # full uncond dropout (unchanged from original)
P_FOREIGN = 0.40      # cross-clip same-speaker prompt (new)
SPK_COS_MIN = 0.80    # safety: accept a foreign clip only if speaker cosine >= this
                      # (corpus random-pair cosine is high, median ~0.78; 0.80 isolates same-voice)
FOREIGN_RETRIES = 8   # random global-pool draws to find a same-speaker foreign clip


class ChatterboxDataset(Dataset):

    def __init__(self, config):
        self.cfg = config
        self.preprocessed_dir = config.preprocessed_dir

        if not os.path.exists(self.preprocessed_dir):
            raise FileNotFoundError(f"Preprocessing folder not found: {self.preprocessed_dir}.")

        self.files = [f for f in os.listdir(self.preprocessed_dir) if f.endswith(".pt")]

        if len(self.files) == 0:
            raise RuntimeError(f"There are no .pt files in the folder: {self.preprocessed_dir}")

        logger.info(f"Dataset loaded. Total sample: {len(self.files)}")

        # Foreign prompts are sampled from the GLOBAL pool (this corpus is only a
        # handful of speakers, so a same-recording-group constraint almost never
        # fires); a speaker-embedding cosine guard (SPK_COS_MIN) keeps the sampled
        # prompt same-voice so we never teach a voice mismatch.
        logger.info(f"[onset-aug] global-pool foreign sampling; {len(self.files)} clips; "
                    f"P_FOREIGN={P_FOREIGN}, P_DROPOUT={P_DROPOUT}, cos>={SPK_COS_MIN}, retries={FOREIGN_RETRIES}")

        self.sot_token = config.start_text_token
        self.eot_token = config.stop_text_token

    def __len__(self):
        return len(self.files)

    def _load(self, filename):
        return torch.load(os.path.join(self.preprocessed_dir, filename))

    def __getitem__(self, idx):

        try:
            filename = self.files[idx]
            data = self._load(filename)

            text_tokens = data["text_tokens"]
            if text_tokens.size(0) > self.cfg.max_text_len - 2:
                text_tokens = text_tokens[:self.cfg.max_text_len - 2]

            sot = torch.tensor([self.sot_token], dtype=torch.long)
            eot = torch.tensor([self.eot_token], dtype=torch.long)
            text_tokens = torch.cat([sot, text_tokens, eot])

            speech_tokens = data["speech_tokens"]
            if speech_tokens.size(0) > self.cfg.max_speech_len:
                speech_tokens = speech_tokens[:self.cfg.max_speech_len]

            speaker_emb = data["speaker_emb"]
            prompt_tokens = data["prompt_tokens"]
            # default: continue-same-clip -> mask the prompt region (first 3s) from loss
            prompt_len = int(prompt_tokens.size(0))

            r = random.random()
            if r < P_DROPOUT:
                # (A) full unconditional dropout: cold start, onset trained
                speaker_emb = torch.zeros_like(speaker_emb)
                prompt_tokens = torch.zeros(1, dtype=torch.long)
                prompt_len = 1
            elif r < P_DROPOUT + P_FOREIGN:
                # (B) cross-clip SAME-SPEAKER foreign prompt: inference-like start,
                #     content onset UNMASKED so the model learns a stable cold start.
                #     Draw random clips from the global pool; accept the first whose
                #     speaker matches (cosine guard) so voice identity is preserved.
                picked_prompt = None
                picked_spk = None
                ref = speaker_emb.flatten().float()
                for _ in range(FOREIGN_RETRIES):
                    cf = self.files[random.randrange(len(self.files))]
                    if cf == filename:
                        continue
                    fd = self._load(cf)
                    fspk = fd["speaker_emb"]
                    cos = torch.nn.functional.cosine_similarity(
                        ref, fspk.flatten().float(), dim=0).item()
                    if cos >= SPK_COS_MIN:
                        picked_prompt = fd["prompt_tokens"]
                        picked_spk = fspk
                        break
                if picked_prompt is not None:
                    # condition on the FOREIGN clip's prompt AND its speaker_emb so the
                    # reference (voice + acoustic prompt) is self-consistent and same-voice
                    # as the target content -> exactly the inference-time setup.
                    prompt_tokens = picked_prompt
                    speaker_emb = picked_spk
                    prompt_len = 1     # foreign prompt -> whole target is fresh content -> train onset
                # else: no same-speaker clip found -> fall through as continue-same-clip

            return {
                "text_tokens": text_tokens,
                "speech_tokens": speech_tokens,
                "speaker_emb": speaker_emb,
                "prompt_tokens": prompt_tokens,
                "prompt_len": prompt_len,
            }

        except Exception as e:
            logger.error(f"Error loading {filename}: {e}")
            return None


def data_collator_standart(batch):

    batch = [item for item in batch if item is not None]
    if not batch:
        return {}

    # Padding
    text_tokens = pad_sequence([x["text_tokens"] for x in batch], batch_first=True, padding_value=0)
    speech_tokens = pad_sequence([x["speech_tokens"] for x in batch], batch_first=True, padding_value=0)
    prompt_tokens = pad_sequence([x["prompt_tokens"] for x in batch], batch_first=True, padding_value=0)

    speaker_embs = torch.stack([x["speaker_emb"] for x in batch])

    # Lengths
    text_lens = torch.tensor([len(x["text_tokens"]) for x in batch], dtype=torch.long)
    speech_lens = torch.tensor([len(x["speech_tokens"]) for x in batch], dtype=torch.long)
    # per-sample prompt mask length (onset-fix): foreign/dropout -> 1, continue -> ~75
    prompt_lens = torch.tensor([x["prompt_len"] for x in batch], dtype=torch.long)

    return {
        "text_tokens": text_tokens,
        "text_token_lens": text_lens,
        "speech_tokens": speech_tokens,
        "speech_token_lens": speech_lens,
        "speaker_emb": speaker_embs,
        "prompt_tokens": prompt_tokens,
        "prompt_lens": prompt_lens,
    }




def data_collator_turbo(batch):

    batch = [item for item in batch if item is not None]
    if not batch:
        return {}

    # 1. Text Tokens Padding
    text_tokens = pad_sequence([x["text_tokens"] for x in batch], batch_first=True, padding_value=0)
    text_lens = torch.tensor([len(x["text_tokens"]) for x in batch], dtype=torch.long)

    # 2. Speech Tokens Padding
    speech_tokens = pad_sequence([x["speech_tokens"] for x in batch], batch_first=True, padding_value=0)
    speech_lens = torch.tensor([len(x["speech_tokens"]) for x in batch], dtype=torch.long)

    # 3. Prompt Tokens Padding
    prompt_tokens = pad_sequence([x["prompt_tokens"] for x in batch], batch_first=True, padding_value=0)
    prompt_lens = torch.tensor([x["prompt_tokens"].shape[0] for x in batch], dtype=torch.long)

    # 4. Speaker Embedding
    speaker_embs = torch.stack([x["speaker_emb"] for x in batch])

    return {
        "text_tokens": text_tokens,
        "text_token_lens": text_lens,
        "speech_tokens": speech_tokens,
        "speech_token_lens": speech_lens,
        "speaker_emb": speaker_embs,
        "prompt_tokens": prompt_tokens,
        "prompt_lens": prompt_lens
    }
