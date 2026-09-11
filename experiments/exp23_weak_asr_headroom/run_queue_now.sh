#!/bin/bash
# Runs the exp23 oracle-ceiling sweeps on one GPU shard, immediately.
#
# Replaces run_queue.sh's `while pgrep -f "extract_signals.py"` wait, which
# livelocked: pgrep -f matches on the full COMMAND LINE, so any transient
# process that merely mentions extract_signals.py -- another watcher's own
# pgrep, an interactive shell command, a grep -- keeps the loop alive
# indefinitely. Two watchers polling for each other never both exit.
#
# If you need to wait for a specific job, pass its PID as WAIT_PID: waiting on
# a pid is exact, where waiting on a name pattern is not.
set -u
cd /mnt/thau08a/aguragain/TFM
source venv/bin/activate
DEVICE="$1"; SHARD="$2"; NSHARD="$3"; WAIT_PID="${4:-}"
if [ -n "$WAIT_PID" ] && kill -0 "$WAIT_PID" 2>/dev/null; then
  echo "=== waiting for pid $WAIT_PID to exit $(date) ==="
  tail --pid="$WAIT_PID" -f /dev/null
fi
for SPEC in "openai/whisper-small oracle_small_errors" "openai/whisper-large-v3 oracle_large_errors"; do
  set -- $SPEC
  echo "=== exp23 $1 / $2 on $DEVICE shard $SHARD $(date) ==="
  venv/bin/python experiments/exp23_weak_asr_headroom/run.py \
    --model "$1" --glossary "$2" --device "$DEVICE" --shard "$SHARD" --num-shards "$NSHARD"
done
echo "=== exp23 queue done on $DEVICE $(date) ==="
