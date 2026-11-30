import os
import torch
import torchaudio
import pandas as pd
from tqdm import tqdm
from src.chatterbox_.tts import ChatterboxTTS, punc_norm
from src.chatterbox_.tts_turbo import ChatterboxTurboTTS
from src.chatterbox_.models.s3tokenizer import S3_SR
from src.utils import setup_logger
from src.config import TrainConfig

# Optional Bengali normalizer — applied before punc_norm when text is Bengali
try:
    from src.chatterbox_.models.tokenizers.bangla import bangla_text_to_phonemes as _bn_normalize
    _HAS_BN_NORMALIZER = True
except ImportError:
    _HAS_BN_NORMALIZER = False


def _is_bengali_text(text: str) -> bool:
    """Return True if the text contains Bengali Unicode characters (U+0980–U+09FF)."""
    return any(0x0980 <= ord(c) <= 0x09FF for c in text)


def normalize_text(text: str) -> str:
    """Apply Bengali normalization when appropriate, then punc_norm."""
    if _HAS_BN_NORMALIZER and _is_bengali_text(text):
        text = _bn_normalize(text)
    return punc_norm(text)


logger = setup_logger(__name__)

def preprocess_dataset_ljspeech(config, tts_engine: ChatterboxTTS):

    # Try reading with header first, fall back to headerless
    data = pd.read_csv(config.csv_path, sep="|", header=None, quoting=3)

    # Detect if first row is a header (check if first column contains a common header name)
    first_val = str(data.iloc[0, 0]).strip().lower()
    if first_val in ('audio_file', 'filename', 'file', 'wav', 'audio'):
        logger.info("Detected header row in CSV, skipping it.")
        data = data.iloc[1:].reset_index(drop=True)

    os.makedirs(config.preprocessed_dir, exist_ok=True)


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tts_engine.ve.to(device)
    tts_engine.s3gen.to(device)

    logger.info(f"Processing dataset... Total: {len(data)}")

    success_count = 0

    SPEECH_STOP_ID = getattr(tts_engine.t3.hp, 'stop_speech_token', 6562)
    for idx, row in tqdm(data.iterrows(), total=len(data)):

        try:

            filename = str(row[0])
            if not filename.endswith(".wav"):
                filename += ".wav"

            # Strip directory prefix if present (e.g., "wavs/audio1.wav" -> "audio1.wav")
            filename = os.path.basename(filename)

            wav_path = os.path.join(config.wav_dir, filename)
            
            if not os.path.exists(wav_path): 
                continue


            wav, sr = torchaudio.load(wav_path)
            
            if wav.shape[0] > 1: 
                wav = wav.mean(dim=0, keepdim=True)
                
            if sr != S3_SR:
                resampler = torchaudio.transforms.Resample(sr, S3_SR)
                wav = resampler(wav)
            
            wav = wav.to(device)


            with torch.no_grad():

                wav_np = wav.cpu().squeeze().numpy()
                
                spk_emb_np = tts_engine.ve.embeds_from_wavs([wav_np], sample_rate=S3_SR)
                speaker_emb = torch.from_numpy(spk_emb_np[0]).cpu()


                s_tokens, _ = tts_engine.s3gen.tokenizer(wav.unsqueeze(0))
                raw_speech_tokens = s_tokens.squeeze().cpu()

                stop_speech_tensor = torch.tensor([SPEECH_STOP_ID], dtype=raw_speech_tokens.dtype)
                speech_tokens = torch.cat([raw_speech_tokens, stop_speech_tensor], dim=0)


                prompt_samples = int(config.prompt_duration * S3_SR)
                if wav.shape[1] < prompt_samples:
                    prompt_wav = torch.nn.functional.pad(wav, (0, prompt_samples - wav.shape[1]))
                    
                else:
                    prompt_wav = wav[:, :prompt_samples]
                
                p_tokens, _ = tts_engine.s3gen.tokenizer(prompt_wav.unsqueeze(0))
                prompt_tokens = p_tokens.squeeze().cpu()


            # Use column 1 (text) - column 2 may be speaker_name in some formats
            raw_text = str(row[1])
            
            clean_text = normalize_text(raw_text)

            if config.is_turbo:
                token_output = tts_engine.tokenizer(clean_text, return_tensors="pt")
                raw_text_tokens = token_output.input_ids[0].cpu()
                
                if tts_engine.tokenizer.eos_token_id is not None:
                    text_eos = torch.tensor([tts_engine.tokenizer.eos_token_id], dtype=raw_text_tokens.dtype)
                    text_tokens = torch.cat([raw_text_tokens, text_eos], dim=0)
                else:
                    text_tokens = raw_text_tokens
            
            else:
                text_tokens = tts_engine.tokenizer.text_to_tokens(clean_text).squeeze(0).cpu()


            save_path = os.path.join(config.preprocessed_dir, filename.replace(".wav", ".pt"))
            
            torch.save({
                "speech_tokens": speech_tokens,
                "speaker_emb": speaker_emb,
                "prompt_tokens": prompt_tokens,
                "text_tokens": text_tokens
            }, save_path)
            
            success_count += 1
        
        except Exception as e:
            logger.error(f"Error ({filename}): {e}")
            continue
        
    logger.info(f"Preprocessing completed! Success: {success_count}/{len(data)}")
    
    

if __name__ == "__main__":

    cfg = TrainConfig()
    
    if cfg.is_turbo:
        EngineClass = ChatterboxTurboTTS
    else:
        EngineClass = ChatterboxTTS
    
    logger.info(f"{EngineClass} engine starting...")
    tts_engine = EngineClass.from_local(cfg.model_dir, device="cpu")
    
    preprocess_dataset_ljspeech(cfg, tts_engine)
