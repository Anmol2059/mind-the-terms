#!/bin/bash
set -u
cd /mnt/thau08a/aguragain/TFM
source venv/bin/activate
tail --pid=1813269 -f /dev/null
echo "=== exp27-small build done, starting exp23 sweep $(date) ==="
venv/bin/python experiments/exp23_weak_asr_headroom/run.py \
  --model openai/whisper-small --glossary exp27_utility_gated_whisper-small \
  --device cuda:0 --shard 0 --num-shards 1
echo "=== exp27-small sweep done $(date) ==="
echo "=== now exp26-small sweep $(date) ==="
venv/bin/python experiments/exp23_weak_asr_headroom/run.py \
  --model openai/whisper-small --glossary exp26_whisper-small \
  --device cuda:0 --shard 0 --num-shards 1
echo "=== exp26-small sweep done $(date) ==="
