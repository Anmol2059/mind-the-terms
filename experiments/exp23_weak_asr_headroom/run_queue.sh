#!/bin/bash
# Waits for the exp18 multi-model extraction to finish, then runs the exp23
# oracle-ceiling sweeps (weak model + strong model) on this GPU shard.
set -u
cd /mnt/thau08a/aguragain/TFM
source venv/bin/activate
DEVICE="$1"; SHARD="$2"; NSHARD="$3"
# don't contend with the medium extraction still in flight
while pgrep -f "extract_signals.py" > /dev/null; do sleep 60; done
echo "=== extraction clear, starting exp23 sweeps on $DEVICE $(date) ==="
for SPEC in "openai/whisper-small oracle_small_errors" "openai/whisper-large-v3 oracle_large_errors"; do
  set -- $SPEC
  echo "=== exp23 $1 / $2 on $DEVICE shard $SHARD $(date) ==="
  venv/bin/python experiments/exp23_weak_asr_headroom/run.py \
    --model "$1" --glossary "$2" --device "$DEVICE" --shard "$SHARD" --num-shards "$NSHARD"
done
echo "=== exp23 queue done on $DEVICE ==="
