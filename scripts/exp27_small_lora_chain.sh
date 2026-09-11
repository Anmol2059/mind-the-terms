#!/bin/bash
# Runs after the exp27/exp26 whisper-small injection sweeps finish (PID-based
# wait, not pattern matching -- see run_queue_now.sh's docstring for why
# pattern matching livelocked earlier tonight). Generates a fresh,
# backend-consistent whisper-small baseline, trains LoRA on whisper-small,
# then scores it against that fresh baseline -- the training-based
# comparison point requested to match what large-v3 already has.
set -u
cd /mnt/thau08a/aguragain/TFM
source venv/bin/activate
WAIT_PID="$1"
if kill -0 "$WAIT_PID" 2>/dev/null; then
  echo "=== waiting for pid $WAIT_PID (exp27/exp26 small sweeps) $(date) ==="
  tail --pid="$WAIT_PID" -f /dev/null
fi

echo "=== generating fresh whisper-small baseline $(date) ==="
venv/bin/python experiments/exp_finetune_baseline/gen_baseline.py \
  --model openai/whisper-small --device cuda:0

echo "=== training LoRA on whisper-small $(date) ==="
venv/bin/python experiments/exp_finetune_baseline/train_lora.py \
  --model openai/whisper-small

echo "=== scoring LoRA vs fresh baseline, whisper-small $(date) ==="
venv/bin/python experiments/exp_finetune_baseline/run.py \
  --model openai/whisper-small --device cuda:0

echo "=== whisper-small LoRA chain done $(date) ==="
