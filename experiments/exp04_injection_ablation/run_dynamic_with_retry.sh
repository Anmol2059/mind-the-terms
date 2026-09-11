#!/bin/bash
# Retries experiments/exp04_injection_ablation/score_dynamic.py on crash,
# resuming from its per-session checkpoint each time. Added after a real
# OOM crash from another user's job on a shared GPU took out an
# unattended overnight run with no way to resume. Tries cuda:0 first,
# falls back to cuda:1 if cuda:0 is the one that's out of memory this time.
cd /mnt/thau08a/aguragain/TFM
source venv/bin/activate

DEVICES=("cuda:0" "cuda:1")
MAX_ATTEMPTS=20
attempt=0

while [ $attempt -lt $MAX_ATTEMPTS ]; do
  attempt=$((attempt+1))
  dev=${DEVICES[$(((attempt - 1) % 2))]}
  echo "=== attempt $attempt, device $dev, $(date) ==="
  venv/bin/python experiments/exp04_injection_ablation/score_dynamic.py --device "$dev"
  code=$?
  if [ $code -eq 0 ]; then
    echo "=== completed successfully on attempt $attempt ==="
    exit 0
  fi
  echo "=== attempt $attempt failed (exit $code), retrying from checkpoint in 30s ==="
  sleep 30
done
echo "=== gave up after $MAX_ATTEMPTS attempts ==="
exit 1
