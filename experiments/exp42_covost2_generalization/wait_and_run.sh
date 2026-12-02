#!/usr/bin/env bash
# Polls both GPUs until one is genuinely idle (low utilization AND
# enough free memory for Whisper-large-v3 + NLLB-3.3B inference), then
# launches exp42 on that GPU. Meant to be started once and left running
# in the background until it either launches the job or is killed.
set -uo pipefail
cd /mnt/thau08a/aguragain/TFM
LOG=experiments/exp42_covost2_generalization/results/wait_and_run.log
mkdir -p experiments/exp42_covost2_generalization/results
FREE_MIB_NEEDED=20000
IDLE_UTIL_MAX=10

echo "$(date) watcher started, pid $$" >> "$LOG"

while true; do
    for gpu in 0 1; do
        read -r util mem_free < <(nvidia-smi --query-gpu=utilization.gpu,memory.free \
            --format=csv,noheader,nounits -i "$gpu")
        util=$(echo "$util" | tr -d ' ')
        mem_free=$(echo "$mem_free" | tr -d ' ')
        if [ "$util" -le "$IDLE_UTIL_MAX" ] && [ "$mem_free" -ge "$FREE_MIB_NEEDED" ]; then
            echo "$(date) GPU $gpu idle (util=${util}%, free=${mem_free}MiB) -- launching exp42" >> "$LOG"
            HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub \
                CUDA_VISIBLE_DEVICES=$gpu \
                venv/bin/python experiments/exp42_covost2_generalization/run.py \
                >> "$LOG" 2>&1
            echo "$(date) exp42 finished with exit code $?" >> "$LOG"
            exit 0
        fi
    done
    sleep 120
done
