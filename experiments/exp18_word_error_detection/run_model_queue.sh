#!/bin/bash
# Sequentially extract word-level confidence signals for a list of Whisper
# checkpoints on one GPU. Used for the cross-model scale study (exp21 ->
# 5 models spanning 39M-1.55B params).
set -u
cd /mnt/thau08a/aguragain/TFM
source venv/bin/activate
DEVICE="$1"; SHARD="$2"; NSHARD="$3"; shift 3
for M in "$@"; do
  echo "=== $M on $DEVICE shard $SHARD/$NSHARD $(date) ==="
  venv/bin/python experiments/exp18_word_error_detection/extract_signals.py \
    --model "$M" --device "$DEVICE" --shard "$SHARD" --num-shards "$NSHARD"
done
echo "=== queue done on $DEVICE ==="
