#!/usr/bin/env bash
# Waits for exp45 or exp46 (the two current EPIC jobs) to finish, then
# launches the 4-shard (6,612-utterance) CoVoST2 pipeline on whichever GPU
# that job was using. Does not wait for mrodriguez's separate, persistent
# job -- that one has been sharing memory fine throughout this session.
set -uo pipefail
cd /mnt/thau08a/aguragain/TFM
LOG=experiments/exp42_covost2_generalization/results_half8shards/wait_and_run.log
mkdir -p experiments/exp42_covost2_generalization/results_half8shards
echo "$(date) watcher started, pid $$" >> "$LOG"

while true; do
    if ! pgrep -f "exp45_scoped_vs_unscoped_w2/run.py" > /dev/null; then
        GPU=0
        echo "$(date) exp45 (GPU0) finished -- launching CoVoST2 4-shard run on GPU $GPU" >> "$LOG"
        break
    fi
    if ! pgrep -f "exp46_attention_weighted_bias_w2/run.py" > /dev/null; then
        GPU=1
        echo "$(date) exp46 (GPU1) finished -- launching CoVoST2 4-shard run on GPU $GPU" >> "$LOG"
        break
    fi
    sleep 60
done

HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub CUDA_VISIBLE_DEVICES=$GPU \
    venv/bin/python experiments/exp42_covost2_generalization/run.py \
    --data-dir data/covost2_half8shards \
    --results-dir experiments/exp42_covost2_generalization/results_half8shards \
    >> "$LOG" 2>&1
echo "$(date) CoVoST2 4-shard run finished with exit code $?" >> "$LOG"
