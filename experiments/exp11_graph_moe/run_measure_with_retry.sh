#!/bin/bash
# One shard of exp11 Stage A (measure_expert_deltas.py) with auto-retry-on-crash,
# resuming from its per-session checkpoint each time. Same pattern as
# exp04's run_dynamic_shard_with_retry.sh — this machine's GPUs are shared
# with other users whose jobs spike memory unpredictably, and a multi-hour
# run must survive that without losing completed work.
#
# Usage: run_measure_with_retry.sh <device> <shard> <num_shards> [glossary]
set -u
cd /mnt/thau08a/aguragain/TFM
source venv/bin/activate

DEVICE="$1"
SHARD="$2"
NUM_SHARDS="$3"
GLOSSARY="${4:-fused_sugd_llm}"

MAX_ATTEMPTS="${MAX_ATTEMPTS:-60}"
RETRY_SLEEP="${RETRY_SLEEP:-120}"
attempt=0

while [ $attempt -lt $MAX_ATTEMPTS ]; do
  attempt=$((attempt+1))
  echo "=== exp11 StageA glossary=$GLOSSARY shard=$SHARD/$NUM_SHARDS attempt $attempt, device $DEVICE, $(date) ==="
  venv/bin/python experiments/exp11_graph_moe/measure_expert_deltas.py \
    --glossary "$GLOSSARY" --device "$DEVICE" --shard "$SHARD" --num-shards "$NUM_SHARDS"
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
