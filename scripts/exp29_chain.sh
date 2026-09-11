#!/bin/bash
set -u
cd /mnt/thau08a/aguragain/TFM
source venv/bin/activate
LOG=results/logs/exp29_chain.log
exec >>"$LOG" 2>&1
PID="$1"
echo "=== waiting for exp29 whisper-small (pid $PID) $(date) ==="
if kill -0 "$PID" 2>/dev/null; then tail --pid="$PID" -f /dev/null; fi
echo "=== exp29 whisper-small done, starting whisper-base $(date) ==="
python experiments/exp29_nllb_side_injection/run.py \
  --model-tag whisper-base --glossary fused_sugd_llm --device cuda:1
echo "=== exp29 whisper-base done $(date) ==="
