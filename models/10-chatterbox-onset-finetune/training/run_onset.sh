#!/usr/bin/env bash
# Onset-augmentation continuation from the dev-selected 4,246 checkpoint, in a SEPARATE engine copy (the original
# toolkit dir and its outputs are untouched). Cross-clip same-speaker prompts (P_FOREIGN 0.4, cosine >= 0.8) with the
# content onset unmasked, the fix that removed onset garble for the 2,530 model. LR 2e-5, 1,500 steps, ckpt every 300.
set -euo pipefail
W=/workspace; S=$W/chatterbox-finetuning; O=$W/cb_onset; K=$W/k4246/onset
rm -rf $O && mkdir -p $O && cp -r $S/src $S/*.py $O/ && ln -s $S/pretrained_models $O/pretrained_models && mkdir -p $O/MyTTSDataset && ln -s $S/MyTTSDataset/preprocess_4246 $O/MyTTSDataset/preprocess_4246
cp $K/dataset_onset.py $O/src/dataset.py; cp $K/config_onset.py $O/src/config.py; cp $K/train_onset.py $O/train.py
cd $O && WARM_ADAPTER=$W/adapters_4246/checkpoint-12000 TOKENIZERS_PARALLELISM=false python train.py > $W/onset_train.log 2> $W/onset_train.err
echo "[$(date +%H:%M:%S)] onset: training done" >> $W/STATUS
