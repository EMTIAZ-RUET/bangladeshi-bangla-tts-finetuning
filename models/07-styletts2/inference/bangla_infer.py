#!/usr/bin/env python3
"""Bangla inference from the current StyleTTS2 checkpoint. Runs on CPU (does NOT touch the
training GPU). Phonemizes/normalizes IDENTICALLY to prepare_dataset.py, and bypasses the
still-untrained style diffusion (alpha=beta=0 -> uses the reference clip's trained style)."""
import sys, yaml, numpy as np, librosa, soundfile as sf, torch, torchaudio, phonemizer
from phonemizer.separator import Separator
from munch import Munch

DEVICE = 'cuda'   # training done -> use the now-free GPU
CKPT = sys.argv[1] if len(sys.argv) > 1 else "/workspace/Models/Bangla/epoch_2nd_latest.pth"
REF  = "/workspace/StyleTTS2/Data/wavs/00000001.wav"   # training-clip reference (trained voice) for GT comparison
OUT_DIR = "/workspace/samples"

import os; os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, "/workspace/StyleTTS2")
os.chdir("/workspace/StyleTTS2")

from models import build_model, load_ASR_models, load_F0_models
from utils import recursive_munch
from meldataset import TextCleaner              # SAME cleaner the training used
from Utils.PLBERT.util import load_plbert
from Modules.diffusion.sampler import DiffusionSampler, ADPM2Sampler, KarrasSchedule

textcleaner = TextCleaner()
to_mel = torchaudio.transforms.MelSpectrogram(n_mels=80, n_fft=2048, win_length=1200, hop_length=300)
MEAN, STD = -4, 4

# --- phoneme normalization: MUST match prepare_dataset.py exactly ---
_PAD="$"; _PUNCT=';:,.!?¡¿—…"«»“” '
_LET="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_IPA=("ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺ"
      "ɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ")
VOCAB=set([_PAD]+list(_PUNCT)+list(_LET)+list(_IPA))
REMAP={"̃":"↑"}
def normalize(ph):
    return "".join(REMAP.get(c, c) for c in ph if c in VOCAB or c in REMAP)

bn = phonemizer.backend.EspeakBackend(language='bn', preserve_punctuation=True,
                                      with_stress=True, language_switch='remove-flags')
SEP = Separator(phone="", word=" ", syllable="")
def phonemize_bn(text):
    ps = bn.phonemize([text], separator=SEP, strip=True)[0]
    return normalize(ps).strip()

def length_to_mask(lengths):
    mask = torch.arange(lengths.max()).unsqueeze(0).expand(lengths.shape[0], -1).type_as(lengths)
    return torch.gt(mask+1, lengths.unsqueeze(1))

def preprocess(wave):
    mt = to_mel(torch.from_numpy(wave).float())
    return (torch.log(1e-5 + mt.unsqueeze(0)) - MEAN) / STD

def compute_style(path):
    wave, sr = librosa.load(path, sr=24000)
    audio, _ = librosa.effects.trim(wave, top_db=30)
    mel = preprocess(audio).to(DEVICE)
    with torch.no_grad():
        ref_s = model.style_encoder(mel.unsqueeze(1))
        ref_p = model.predictor_encoder(mel.unsqueeze(1))
    return torch.cat([ref_s, ref_p], dim=1)

print("loading config + aux models...", flush=True)
config = yaml.safe_load(open("Configs/config_bangla_ft.yml"))
text_aligner = load_ASR_models(config['ASR_path'], config['ASR_config'])
pitch_extractor = load_F0_models(config['F0_path'])
plbert = load_plbert(config['PLBERT_dir'])
model_params = recursive_munch(config['model_params'])
model = build_model(model_params, text_aligner, pitch_extractor, plbert)
_ = [model[k].eval() for k in model]
_ = [model[k].to(DEVICE) for k in model]

print("loading checkpoint:", CKPT, flush=True)
params = torch.load(CKPT, map_location='cpu')['net']
for key in model:
    if key in params:
        try:
            model[key].load_state_dict(params[key])
        except Exception:
            from collections import OrderedDict
            sd = OrderedDict((k[7:] if k.startswith('module.') else k, v) for k, v in params[key].items())
            model[key].load_state_dict(sd, strict=False)
_ = [model[k].eval() for k in model]

sampler = DiffusionSampler(model.diffusion.diffusion, sampler=ADPM2Sampler(),
                           sigma_schedule=KarrasSchedule(sigma_min=0.0001, sigma_max=3.0, rho=9.0),
                           clamp=False)

def inference(text, ref_s, alpha=0.0, beta=0.0, diffusion_steps=5, embedding_scale=1):
    ps = phonemize_bn(text)
    print("   phonemes:", ps[:90], flush=True)
    tokens = textcleaner(ps); tokens.insert(0, 0)
    tokens = torch.LongTensor(tokens).to(DEVICE).unsqueeze(0)
    with torch.no_grad():
        il = torch.LongTensor([tokens.shape[-1]]).to(DEVICE)
        tmask = length_to_mask(il).to(DEVICE)
        t_en = model.text_encoder(tokens, il, tmask)
        bert_dur = model.bert(tokens, attention_mask=(~tmask).int())
        d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
        s_pred = sampler(noise=torch.randn((1, 256)).unsqueeze(1).to(DEVICE),
                         embedding=bert_dur, embedding_scale=embedding_scale,
                         features=ref_s, num_steps=diffusion_steps).squeeze(1)
        s = s_pred[:, 128:]; ref = s_pred[:, :128]
        ref = alpha*ref + (1-alpha)*ref_s[:, :128]     # alpha=0 -> pure reference style
        s   = beta*s   + (1-beta)*ref_s[:, 128:]       # beta=0  -> pure reference prosody
        d = model.predictor.text_encoder(d_en, s, il, tmask)
        x, _ = model.predictor.lstm(d)
        duration = torch.sigmoid(model.predictor.duration_proj(x)).sum(axis=-1)
        pred_dur = torch.round(duration.squeeze()).clamp(min=1)
        # StyleTTS2 PR #276 fix: the end-pulse comes from the duration predictor over-predicting
        # the final punctuation token's length -> clamp it to 1 frame so no trailing noise is generated.
        if len(text.strip()) > 0 and not text.strip()[-1].isalnum():
            pred_dur[-1] = 1
        aln = torch.zeros(il, int(pred_dur.sum().data))
        cf = 0
        for i in range(aln.size(0)):
            aln[i, cf:cf+int(pred_dur[i].data)] = 1; cf += int(pred_dur[i].data)
        en = (d.transpose(-1, -2) @ aln.unsqueeze(0).to(DEVICE))
        if model_params.decoder.type == "hifigan":
            a = torch.zeros_like(en); a[:, :, 0] = en[:, :, 0]; a[:, :, 1:] = en[:, :, 0:-1]; en = a
        F0_pred, N_pred = model.predictor.F0Ntrain(en, s)
        asr = (t_en @ aln.unsqueeze(0).to(DEVICE))
        if model_params.decoder.type == "hifigan":
            a = torch.zeros_like(asr); a[:, :, 0] = asr[:, :, 0]; a[:, :, 1:] = asr[:, :, 0:-1]; asr = a
        out = model.decoder(asr, F0_pred, N_pred, ref.squeeze().unsqueeze(0))
    # Reverted to clamp-only ending (the preferred version): duration-clamp removes the end-noise,
    # then just the original -50 trim. No fade/pad.
    return out.squeeze().cpu().numpy()[..., :-50]

ref_s = compute_style(REF)
# custom sentences: one per line in /workspace/infer_text.txt (falls back to defaults)
if os.path.exists("/workspace/infer_text.txt"):
    texts = [l.strip() for l in open("/workspace/infer_text.txt", encoding="utf-8") if l.strip()]
else:
    texts = [
        "আমি বাংলায় কথা বলি।",
        "আপনাকে স্বাগতম, আমরা আপনাকে সাহায্য করতে প্রস্তুত।",
        "আজ আবহাওয়া খুব সুন্দর।",
    ]
for i, t in enumerate(texts):
    print(f"[{i}] {t}", flush=True)
    wav = inference(t, ref_s, alpha=0.0, beta=0.0, diffusion_steps=5)
    p = f"{OUT_DIR}/sample_{i}.wav"
    sf.write(p, wav, 24000)
    print(f"    -> {p}  ({len(wav)/24000:.1f}s)", flush=True)
print("INFERENCE_DONE", flush=True)
