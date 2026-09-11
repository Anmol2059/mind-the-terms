#!/bin/bash
# Waits for the exp18 extraction and exp23 sweeps to finish, then produces
# every remaining number in one pass. Everything here is either CPU-only or a
# small one-off GPU job; nothing re-decodes.
#
#   1. term-translation cache fill  (GPU, ~1.3k short strings, the only GPU step)
#   2. exp14 grounded semantic TermAcc   (CPU, needs step 1)
#   3. exp21 full 5-model scale curve    (CPU)
#   4. exp23 oracle budget sweep         (CPU)
set -u
cd /mnt/thau08a/aguragain/TFM
source venv/bin/activate
LOG=results/logs/after_gpu.log
mkdir -p results/logs

{
echo "=== waiting for extraction + exp23 to clear $(date) ==="
# also wait on exp23's queue WRAPPERS, not just run.py: between the
# extraction exiting and the first sweep spawning there is a polling gap
# in which no python is running but exp23 has not yet started.
while pgrep -f "extract_signals.py|exp23_weak_asr_headroom" > /dev/null; do sleep 60; done
echo "=== GPUs clear $(date) ==="

echo; echo "### 1. filling term-translation cache (GPU) ###"
venv/bin/python experiments/exp14_llm_judge_semantic_termacc/fill_translation_cache.py --device cuda:0

echo; echo "### 2. exp14 grounded semantic TermAcc ###"
venv/bin/python experiments/exp14_llm_judge_semantic_termacc/rescore_grounded.py

echo; echo "### 3. exp21 cross-model scale curve (5 models) ###"
venv/bin/python experiments/exp21_cross_model_generalization/analyze.py --boot 300

echo; echo "### 4. exp23 oracle budget sweep ###"
venv/bin/python experiments/exp23_weak_asr_headroom/analyze.py --boot 2000

echo; echo "=== all done $(date) ==="
} 2>&1 | tee -a "$LOG"
