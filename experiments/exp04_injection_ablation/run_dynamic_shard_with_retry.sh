#!/bin/bash
# Runs one shard of score_dynamic.py with auto-retry-on-crash, resuming
# from its checkpoint each time. Generalized from run_dynamic_with_retry.sh
# to take glossary/device/shard/num-shards as arguments, for running the
# SUGD-alone vs fused comparison across both GPUs at once.
#
# Usage: run_dynamic_shard_with_retry.sh <glossary> <device> <shard> <num_shards> [tau] [beta]
set -u
cd /mnt/thau08a/aguragain/TFM
source venv/bin/activate

GLOSSARY="$1"
DEVICE="$2"
SHARD="$3"
NUM_SHARDS="$4"
TAU="${5:-0.01}"
BETA="${6:-100.0}"

MAX_ATTEMPTS="${MAX_ATTEMPTS:-20}"
RETRY_SLEEP="${RETRY_SLEEP:-30}"
attempt=0

while [ $attempt -lt $MAX_ATTEMPTS ]; do
  attempt=$((attempt+1))
  echo "=== glossary=$GLOSSARY shard=$SHARD/$NUM_SHARDS attempt $attempt, device $DEVICE, $(date) ==="
  venv/bin/python experiments/exp04_injection_ablation/score_dynamic.py \
    --glossary "$GLOSSARY" --device "$DEVICE" --shard "$SHARD" --num-shards "$NUM_SHARDS" \
    --tau "$TAU" --beta "$BETA"
  code=$?
  if [ $code -eq 0 ]; then
    echo "=== shard $SHARD completed successfully on attempt $attempt ==="
    exit 0
  fi
  echo "=== attempt $attempt failed (exit $code), retrying from checkpoint in ${RETRY_SLEEP}s ==="
  sleep "$RETRY_SLEEP"
done
echo "=== shard $SHARD gave up after $MAX_ATTEMPTS attempts ==="
exit 1
