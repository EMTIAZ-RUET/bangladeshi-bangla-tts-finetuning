#!/usr/bin/env bash
# PROTOCOL_ML.md chain for ONE language on a pod (resumable): prep -> CHAR (centroid) train -> SUB300 and SUB2000
# (letter-built from CHAR) trains; each final adapter is evaluated on the FLEURS test set (MMS-1b-all CER + SECS) while the
# next one trains; human floor; M3 drift. Trainings are serialised per pod by a lock. Results -> HF ml_results/<lang>.tgz.
# usage: run_lang.sh <lang> [pilot]      (pilot = CHAR + human floor only, for the go/no-go gate)
set -uo pipefail
L=$1; MODE=${2:-full}; ST=${STEPS:-5000}; X=$([ "$ST" = 5000 ] || echo "_s$ST"); W=/workspace; K=$W/k4246; V4=$K/v4; R=$W/ml/$L; ENGSRC=$W/chatterbox-finetuning; AV=$W/asrvenv/bin/python
say(){ echo "[$(date +%H:%M:%S)] ml-$L: $*" | tee -a $W/STATUS; }
fail(){ say "FAILED: $*"; exit 1; }
export HF_TOKEN=$(cat $W/.hf_token) HUGGING_FACE_HUB_TOKEN=$(cat $W/.hf_token) HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false LANG_TAG="[$L]"
mkdir -p $R
nvocab(){ python -c "import json;print(len(json.load(open('$V4/ml/$L/tok_$1.json',encoding='utf-8'))['model']['vocab']))"; }
[ -f $R/PREP_DONE ] || { python $V4/prep_ml.py $L > $R/prep.log 2>&1 || fail "prep (see $R/prep.log)"; }
say "data ready: $(tail -1 $R/prep.log)"
engine(){ # cond preprocess(0/1)
  local c=$1 E=$R/eng_$1$X
  if [ ! -f $E/READY ]; then
    rm -rf $E; mkdir -p $E/pretrained_models $E/MyTTSDataset $R/pre_$c
    cp -r $ENGSRC/src $E/; cp $V4/train_ml.py $E/train.py; cp $K/onset/dataset_onset.py $E/src/dataset_onset.py
    for f in t3_cfg.safetensors s3gen.safetensors ve.safetensors conds.pt; do ln -sf $W/_base/pretrained_models/$f $E/pretrained_models/$f; done
    cp $V4/ml/$L/tok_$c.json $E/pretrained_models/tokenizer.json
    ln -sfn $R/data/MyTTSDataset/wavs $E/MyTTSDataset/wavs; ln -sfn $R/data/MyTTSDataset/metadata.csv $E/MyTTSDataset/metadata.csv
    ln -sfn $R/pre_$c $E/MyTTSDataset/preprocess_$c; touch $E/READY
  fi
  (cd $E && python $K/v2/make_config.py src/config.py vocab=$(nvocab $c) pre_dir=./MyTTSDataset/preprocess_$c out_dir=./out seed=42 workers=4 max_steps=$ST save_steps=2500 preprocess=$2 > /dev/null \
    && sed -i 's/max_text_len: int = 256/max_text_len: int = 400/' src/config.py && grep -q 'max_text_len: int = 400' src/config.py) || fail "config $c"
  echo $E; }
train(){ # cond [comp_init.pt]
  local c=$1 E=$R/eng_$1$X
  [ -f $R/adapter_$c$X/adapter_model.safetensors ] && return 0
  say "train $c$X (vocab $(nvocab $c), $ST steps)"
  ( flock 9; cd $E && COMP_INIT=${2:-} python train.py > $R/train_$c$X.log 2>&1 ) 9>$W/.train.lock
  [ -f $E/out/new_lang_adapter/adapter_model.safetensors ] || fail "train $c$X produced no adapter (see $R/train_$c$X.log)"
  rm -rf $R/adapter_$c$X; cp -r $E/out/new_lang_adapter $R/adapter_$c$X; rm -rf $E/out/checkpoint-*
  python - <<PY || say "WARNING adapter upload $c"
from huggingface_hub import HfApi
api = HfApi(); api.upload_folder(folder_path="$R/adapter_$c$X", path_in_repo="ml-$L-$c$X/final", repo_id="EMTIAZZ/bangladeshi-bangla-tts-training-checkpoints", commit_message="ml $L $c")
PY
  say "trained $c$X"; }
evaluate(){ # cond
  local c=$1 B=$R/bundle_$1$X O=$R/test_$1$X
  [ -f $O/scores_d1.csv ] && return 0
  rm -rf $B; mkdir -p $B/pretrained_models $O; cp -r $W/_inf/inference/* $B/
  for f in t3_cfg.safetensors s3gen.safetensors ve.safetensors conds.pt; do ln -sf $W/_base/pretrained_models/$f $B/pretrained_models/$f; done
  cp $V4/ml/$L/tok_$c.json $B/pretrained_models/tokenizer.json; nvocab $c > $B/NEW_VOCAB_SIZE.txt; ln -sfn $R/adapter_$c$X $B/adapter
  python $V4/gen_ml.py $B $O $V4/ml/$L/test.tsv $R/ref.wav $L > $O.gen.log 2>&1 || fail "gen $c (see $O.gen.log)"
  $AV $V4/score_ml.py $L $V4/ml/$L/test.tsv $O/scores_d1.csv $O/d1 --ref $R/ref.wav > $O.score.log 2>&1 || fail "score $c (see $O.score.log)"
  say "scored $c$X: $(tail -1 $O.score.log)"; }
# ---- human floor (same ASR, one FLEURS recording per test sentence)
[ -f $R/human_scores.csv ] || { $AV $V4/score_ml.py $L $V4/ml/$L/test.tsv $R/human_scores.csv $R/human/d1 > $R/human.log 2>&1 || fail "human floor"; say "human floor: $(tail -1 $R/human.log)"; }
# ---- CHAR
E=$(engine char 1); [ -n "$(ls $R/pre_char 2>/dev/null)" ] || { (cd $E && PREPROCESS_ONLY=1 python train.py > $R/preprocess.log 2>&1) || fail "preprocess"; }
say "preprocessed $(ls $R/pre_char | wc -l) clips"
engine char 0 > /dev/null; train char
evaluate char &
if [ "$MODE" = pilot ]; then wait; say "PILOT DONE"; exit 0; fi
# ---- SUB300, SUB2000 (letter-built from CHAR; same speech data, text re-encoded)
[ -f $R/pre_check_ok ] || { python $V4/reencode_ml.py $V4/ml/$L/tok_char.json $R/pre_char /tmp/x $R/data/MyTTSDataset/metadata.csv --check > $R/reencode_check.log 2>&1 && touch $R/pre_check_ok || fail "re-encode check (see $R/reencode_check.log)"; }
for c in sub300 sub2000; do
  [ -n "$(ls $R/pre_$c 2>/dev/null)" ] || python $V4/reencode_ml.py $V4/ml/$L/tok_$c.json $R/pre_char $R/pre_$c $R/data/MyTTSDataset/metadata.csv > $R/reencode_$c.log 2>&1 || fail "re-encode $c"
  [ -f $R/init_$c$X.pt ] || python $V4/comp_init_ml.py $R/adapter_char$X $V4/ml/$L/tok_char.json $V4/ml/$L/tok_$c.json $R/init_$c$X.pt > $R/init_$c$X.log 2>&1 || fail "init $c"
  engine $c 0 > /dev/null; train $c $R/init_$c$X.pt; evaluate $c &
done
wait
python $V4/drift_ml.py $L "$X" > $R/drift$X.log 2>&1 || say "WARNING drift"
cd $R && tar czf $W/ml_results_$L.tgz human_scores.csv test_*/scores_d1.csv test_*.score.log drift*.json prep.log init_*.log reencode_check.log $(ls train_*.log) 2>/dev/null
python - <<PY || fail "upload results"
from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj="$W/ml_results_$L.tgz", path_in_repo="ml_results/$L.tgz", repo_id="EMTIAZZ/bangladeshi-bangla-tts-training-checkpoints", commit_message="ml results $L")
PY
say "DONE"
