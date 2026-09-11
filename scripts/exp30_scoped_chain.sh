#!/bin/bash
set -u
cd /mnt/thau08a/aguragain/TFM
source venv/bin/activate
exec >>results/logs/exp30_scoped_chain.log 2>&1
echo "=== exp30 SCOPED bias (collapse fix), all 3 models START $(date) ==="
for TAG in whisper-large-v3 whisper-small whisper-base; do
  echo "--- $TAG START $(date) ---"
  python experiments/exp30_counterfactual_dual_gate/run.py \
    --model-tag "$TAG" --glossary fused_sugd_llm --scoped --device cuda:1
  echo "--- $TAG DONE $(date) ---"
done
echo "=== exp30 scoped complete $(date) ==="
