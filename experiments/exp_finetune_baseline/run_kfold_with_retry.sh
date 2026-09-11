#!/bin/bash
# Runs the K-fold LoRA cross-validation with auto-retry on crash. Given
# this is a many-hour, fully unattended run sharing an already-contended
# GPU, retries generously (many attempts, longer sleep) rather than
# giving up quickly -- kfold_finetune.py itself is checkpointed at both
# the per-fold and per-session-within-a-fold granularity, so a crash at
# any point loses at most one in-flight session's compute, never a whole
# fold or the run so far.
#
# Takes a PHYSICAL GPU INDEX (0 or 1), not a "cuda:N" string, and exports
# CUDA_VISIBLE_DEVICES to remap it to the process-local cuda:0 -- found
# 2026-08-24 that train_lora()'s Seq2SeqTrainer silently re-pins the
# model to physical GPU0 inside Trainer.__init__ (_move_model_to_device
# uses args.device, which defaults to GPU0 regardless of the model.to()
# call already made), so passing --device cuda:1 straight through to
# kfold_finetune.py does NOT actually keep training on GPU1. Remapping
# via CUDA_VISIBLE_DEVICES is this repo's existing workaround for this
# class of bug (see docs/plan.md's exp_finetune_baseline note).
set -u
cd /mnt/thau08a/aguragain/TFM
source venv/bin/activate

GPU_INDEX="${1:-0}"
K="${2:-5}"
SEED="${3:-42}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-60}"
RETRY_SLEEP="${RETRY_SLEEP:-120}"
attempt=0
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"

while [ $attempt -lt $MAX_ATTEMPTS ]; do
  attempt=$((attempt+1))
  echo "=== kfold attempt $attempt, physical GPU $GPU_INDEX (remapped to cuda:0), $(date) ==="
  venv/bin/python experiments/exp_finetune_baseline/kfold_finetune.py --device cuda:0 --k-folds "$K" --seed "$SEED"
  code=$?
  if [ $code -eq 0 ]; then
    echo "=== kfold completed successfully on attempt $attempt ==="
    exit 0
  fi
  echo "=== attempt $attempt failed (exit $code), retrying (fold/session-checkpointed) in ${RETRY_SLEEP}s ==="
  sleep "$RETRY_SLEEP"
done
echo "=== kfold gave up after $MAX_ATTEMPTS attempts ==="
exit 1
