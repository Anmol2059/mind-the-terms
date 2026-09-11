#!/bin/bash
# Waits for exp27's Component A glossary build (PID-based, not pattern
# matching -- see run_queue_now.sh's docstring for why pattern matching
# livelocked exp23 earlier this session) then runs the full injection sweep
# against it, same procedure already used for exp26's glossary, so it is
# directly comparable to both the oracle ceiling and exp26's own result.
set -u
cd /mnt/thau08a/aguragain/TFM
source venv/bin/activate
BUILD_PID="$1"
if kill -0 "$BUILD_PID" 2>/dev/null; then
  echo "=== waiting for exp27 build pid $BUILD_PID $(date) ==="
  tail --pid="$BUILD_PID" -f /dev/null
fi
echo "=== build done, starting exp23 sweep against exp27_utility_gated $(date) ==="
venv/bin/python experiments/exp23_weak_asr_headroom/run.py \
  --model openai/whisper-large-v3 --glossary exp27_utility_gated \
  --device cuda:0 --shard 0 --num-shards 1
echo "=== exp27 sweep done $(date) ==="
