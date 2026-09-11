#!/bin/bash
set -u
cd /mnt/thau08a/aguragain/TFM
source venv/bin/activate
LOG=results/logs/exp30_chain.log
exec >>"$LOG" 2>&1
PID="$1"
echo "=== waiting for exp29 large-v3 (pid $PID) to free GPU1 $(date) ==="
if kill -0 "$PID" 2>/dev/null; then
  while kill -0 "$PID" 2>/dev/null; do sleep 15; done
fi
echo "=== exp29 large-v3 done, starting exp30 (all 3 models) $(date) ==="

for TAG in whisper-large-v3 whisper-small whisper-base; do
  echo "--- exp30 $TAG START $(date) ---"
  python experiments/exp30_counterfactual_dual_gate/run.py \
    --model-tag "$TAG" --glossary fused_sugd_llm --device cuda:1
  echo "--- exp30 $TAG DONE $(date) ---"
done

echo "=== exp30 all models complete $(date) ==="
