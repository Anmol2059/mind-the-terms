#!/bin/bash
# Reruns the logit-only-fixed condition (score.py) cleanly against the
# now-stable, SUGD-fix-corrected fused/ glossaries -- addressing the
# data-integrity issue flagged in thesis Ch.7 (the original run's window
# overlapped a concurrent glossary rewrite, see results/tables/exp04_injection_ablation.md).
# Retries on crash, resuming from its per-session checkpoint each time,
# same pattern as run_dynamic_with_retry.sh.
cd /mnt/thau08a/aguragain/TFM
source venv/bin/activate

DEVICES=("cuda:1" "cuda:0")
MAX_ATTEMPTS=20
attempt=0

while [ $attempt -lt $MAX_ATTEMPTS ]; do
  attempt=$((attempt+1))
  dev=${DEVICES[$(((attempt - 1) % 2))]}
  echo "=== attempt $attempt, device $dev, $(date) ==="
  venv/bin/python experiments/exp04_injection_ablation/score.py --device "$dev"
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
