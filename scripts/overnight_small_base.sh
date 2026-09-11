#!/bin/bash
# Overnight queue, 2026-08-31. Runs unattended; safe to close Claude/terminal.
#
# Ordering rationale (decided rather than asked, since the author is asleep):
#   Tier 1  the two experiments that decide whether the thesis's method has
#           any life left on a weaker model. exp12 first because it is the
#           cheapest decisive diagnostic -- if the already-correct wall holds
#           on small/base too, the negative result is general and Tier 2
#           matters much less.
#   Tier 2  breadth: same ablation on other glossaries, the base-model oracle
#           curve, and a clean per-model baseline.
#
# Every step is checkpointed and resumable: rerunning this script skips
# sessions already done. Only cuda:0 is used -- GPU 1 belongs to another user.
set -u
cd /mnt/thau08a/aguragain/TFM
source venv/bin/activate
LOG=results/logs/overnight_small_base.log
mkdir -p results/logs
exec >>"$LOG" 2>&1

step () {  # step <label> <cmd...>
  echo ""
  echo "=================================================================="
  echo "=== $1 :: START $(date '+%F %T')"
  echo "=================================================================="
  shift
  "$@"
  echo "=== rc=$? :: END $(date '+%F %T')"
}

echo ""
echo "##################################################################"
echo "### OVERNIGHT QUEUE START $(date '+%F %T')"
echo "##################################################################"

# --- wait for whatever is already mid-flight (exp23/exp26/exp27/LoRA small) --
for pid in $(pgrep -u "$USER" -f "exp23_weak_asr_headroom/run.py" ; \
             pgrep -u "$USER" -f "exp27_small_after_build.sh" ; \
             pgrep -u "$USER" -f "exp27_small_lora_chain.sh"); do
  if kill -0 "$pid" 2>/dev/null; then
    echo "waiting for already-running pid $pid ..."
    tail --pid="$pid" -f /dev/null
  fi
done
echo "in-flight jobs finished, starting queue $(date '+%F %T')"

# ============================ TIER 1 ======================================
# The decisive question: does the "ASR is already correct" wall that killed
# every injection result on large-v3 also hold on a genuinely weaker model?
step "T1.1 exp12 ASR-side push check :: whisper-small" \
  python experiments/exp12_asr_side_push_check/run_small_base.py \
    --model openai/whisper-small --glossary fused_sugd_llm --device cuda:0

step "T1.2 exp12 ASR-side push check :: whisper-base" \
  python experiments/exp12_asr_side_push_check/run_small_base.py \
    --model openai/whisper-base --glossary fused_sugd_llm --device cuda:0

# The actual method, end to end, where headroom should exist.
step "T1.3 exp04 injection ablation end-to-end :: whisper-small" \
  python experiments/exp04_injection_ablation/score_small_base.py \
    --model openai/whisper-small --glossary fused_sugd_llm --device cuda:0

step "T1.4 exp04 injection ablation end-to-end :: whisper-base" \
  python experiments/exp04_injection_ablation/score_small_base.py \
    --model openai/whisper-base --glossary fused_sugd_llm --device cuda:0

# ============================ TIER 2 ======================================
# Discovery-method comparison on a weak model (this is row 02 restated: same
# pipeline, different glossary, so the glossaries are compared where headroom
# actually exists rather than against the large-v3 ceiling).
step "T2.1 exp04 ablation :: whisper-small, sugd glossary" \
  python experiments/exp04_injection_ablation/score_small_base.py \
    --model openai/whisper-small --glossary sugd --device cuda:0

step "T2.2 exp04 ablation :: whisper-small, ragm glossary (row 07)" \
  python experiments/exp04_injection_ablation/score_small_base.py \
    --model openai/whisper-small --glossary ragm --device cuda:0

step "T2.3 exp04 ablation :: whisper-small, 3-method fused glossary" \
  python experiments/exp04_injection_ablation/score_small_base.py \
    --model openai/whisper-small --glossary fused --device cuda:0

# Oracle headroom curve on base, to complete the shape against error rate
# (small and large-v3 already done).
step "T2.4 build oracle glossary from exp18 base-model error labels" \
  python experiments/exp23_weak_asr_headroom/make_oracle_glossary.py \
    --tag _whisper-base --out oracle_base_errors
step "T2.5 exp23 oracle headroom sweep :: whisper-base" \
  python experiments/exp23_weak_asr_headroom/run.py \
    --model openai/whisper-base --glossary oracle_base_errors \
    --device cuda:0 --shard 0 --num-shards 1

# Clean per-model unadapted baseline (row 01), HF-transformers path.
step "T2.6 fresh baseline :: whisper-base" \
  python experiments/exp_finetune_baseline/gen_baseline.py \
    --model openai/whisper-base --device cuda:0

echo ""
echo "##################################################################"
echo "### OVERNIGHT QUEUE COMPLETE $(date '+%F %T')"
echo "##################################################################"
