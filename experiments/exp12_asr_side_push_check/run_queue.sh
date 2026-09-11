#!/bin/bash
# Runs a list of glossary conditions sequentially on one GPU, exp12 (ASR-side push check).
# Usage: run_queue.sh <device> <glossary1> <glossary2> ...
set -u
cd /mnt/thau08a/aguragain/TFM
source venv/bin/activate
DEVICE="$1"; shift
for G in "$@"; do
  echo "=== exp12 glossary=$G device=$DEVICE $(date) ==="
  venv/bin/python experiments/exp12_asr_side_push_check/run.py --glossary "$G" --device "$DEVICE"
done
echo "=== queue on $DEVICE complete ==="
