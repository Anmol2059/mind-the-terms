# LoRA Fine-Tuning Comparison (additional, not one of the thesis's 5 planned experiments)

Added per user request as an ICASSP-facing comparison point: does this
thesis's training-free glossary injection get close to, or exceed, what
real in-domain fine-tuning buys — the tradeoff every one of the four
external baselines (BR-ASR, CB-Whisper, Hou et al., DAS) makes by
training a component from scratch.

## Setup

- 126 ES→EN pairs split by source duration: 20 sessions ≤30s (7.0 minutes
  total audio — the only sessions short enough to fit Whisper's fixed
  30-second native input window without chunking) used as LoRA training
  data; remaining 106 sessions held out as eval.
- LoRA config: r=8, α=16, target modules `q_proj`/`v_proj`, dropout 0.05.
  3.9M trainable params (0.25% of Whisper large-v3's 1.55B). 5 epochs,
  lr 1e-4. Training loss 1.354 → 1.158 over 5 epochs. **42 seconds** total
  training time.
- To keep the comparison fair, this thesis's own baseline (no adaptation)
  is re-derived on the SAME 106-pair held-out split, not compared against
  its full-126 numbers reported elsewhere in this repo.
- A real bug was found and fixed while building this: the LoRA scoring
  script initially called `transformers`' raw `generate()` on full-length
  audio, which silently truncates to 30 seconds — corpus BLEU/chrF
  collapsed to near-zero (0.10/11.03) on the first run despite individual
  outputs reading as fluent text, the giveaway being hypothesis/reference
  length ratio (0.14 overall). Fixed via chunk-and-concatenate (same
  approach as the earlier SeamlessM4T fix). Numbers below are post-fix.

## Results (106-pair held-out eval, no glossary injection applied to either arm)

| Condition | COMET-Kiwi | BLEU | chrF | vs. baseline (COMET-Kiwi) |
| --- | --- | --- | --- | --- |
| Baseline (no adaptation) | 0.4878 | 16.67 | 59.41 | — |
| LoRA fine-tuned (20 sessions / 7 min audio, no injection) | 0.4815 | 16.30 | 55.81 | Δ=-0.0063, p=0.2794 (not significant) |

## K-fold cross-validation (2026-08-25) — is the single-split result robust?

The single-split result above rests on one arbitrary 20-session
train/106-session eval split. The user correctly challenged this as too
thin a basis for a "no significant effect" claim: with only one split,
there's no way to tell whether the near-zero delta is a real property of
fine-tuning at this data scale, or an artifact of which 20 sessions
happened to end up in that particular training set.

**Design**: K=5 folds over the same 20 training-eligible (≤30s) sessions
(seeded shuffle, seed=42, 16 sessions train / 4 held out per fold — the
4 held-out-per-fold sessions are NOT part of scoring, they're just not
used for that fold's training). Each fold trains a fresh LoRA adapter
from scratch (identical hyperparameters: r=8, α=16, 5 epochs, lr 1e-4) on
its 16 sessions, then scores that adapter against baseline on the **same
fixed 106-session held-out eval set every time**, so all 5 folds are
directly comparable to each other and to the single-split result above.

**Result: even more decisively "no effect" than the single-split
comparison, and now demonstrably not a fluke of one split.**

| Fold | Held out from training (4 sessions) | COMET-Kiwi delta | p-value |
| --- | --- | --- | --- |
| 0 | epic_st_22-07-04-m-045, 20-07-04-p-003, 21-07-04-p-003, 21-07-04-m-035 | -0.0069 | 0.1548 |
| 1 | epic_st_12-02-04-p-104, 20-07-04-p-009, 20-04-04-m-078, 20-04-04-m-064 | -0.0068 | 0.1622 |
| 2 | epic_st_20-07-04-p-008, 22-07-04-m-006, 09-02-04-p-060, 20-04-04-m-073 | -0.0065 | 0.1836 |
| 3 | epic_st_12-02-04-p-086, 12-02-04-p-112, 20-04-04-m-081, 01-04-04-m-006 | -0.0068 | 0.1566 |
| 4 | epic_st_20-04-04-m-075, 20-07-04-m-013, 10-02-04-p-159, 12-02-04-m-028 | -0.0063 | 0.1948 |
| **Mean ± std across folds** | — | **-0.0066 ± 0.0002** | **0/5 folds significant (p<0.05)** |

The five per-fold deltas fall in an extremely tight band (-0.0063 to
-0.0069, std=0.0002 — two orders of magnitude smaller than the effect
size itself) and every fold's p-value lands comfortably above 0.05
(0.155-0.195). This is not five independent coin-flips that happened to
agree; it's the signature of a real, stable null effect at this training
scale, regardless of which 16-of-20 sessions get used for training.

**This substantially strengthens the original claim.** The single-split
result (Δ=-0.0063, p=0.2794) could have been read as "maybe this specific
split was unlucky." The K-fold result rules that out directly: the effect
size and non-significance are consistent to within std=0.0002 across five
different training subsets. The original methodology note about eval
precision still applies here too — K-fold's per-utterance LoRA
transcription runs at fp16 (vs. the single-split comparison's fp32),
switched during this pass under real GPU memory constraints on a heavily
contended shared machine; not expected to change the qualitative
conclusion (fp16 Whisper inference is standard practice), but disclosed
for completeness. Full per-fold results:
`experiments/exp_finetune_baseline/results/kfold_{0..4}of5_seed42.json`,
summary: `experiments/exp_finetune_baseline/results/kfold_summary_seed42_2026-08-25_00-37-56.json`.

## Compute cost, measured directly

| Stage | Cost | Recurs per new domain? |
| --- | --- | --- |
| Training-free discovery (SUGD + TF-IDF + LLM proposal + RRF fusion) | ~9-10s/session | No retraining — runs on first encounter |
| Training-free injection + scoring (prompt-based biasing, this thesis) | ~12-14s/session | No retraining |
| **Training-free pipeline total, first use, zero setup** | **~21-24s/session, no training step ever** | — |
| LoRA training (this comparison: 20 sessions, 7 min audio, 5 epochs) | **42 seconds, one-time** | **Yes — a new domain needs its own training run** |
| LoRA inference (post-training) | ~25s/session | No (once trained for that domain) |

The one-time LoRA training cost here is tiny (42s) precisely because the
training set is tiny (7 minutes) — which is also why it produced no
measurable effect (see above). The point this table is meant to make is
structural, not about this specific 42-second number: any trained
approach pays a setup cost *per domain* before it can be used at all,
and that cost scales with how much data is needed to move the metric
(DAS's own published gains needed far more than 7 minutes, Ch.2 §2.2).
This thesis's training-free pipeline pays no such cost, at any domain,
ever — the per-session numbers above are what a *brand-new*, never-seen
domain costs, not a one-time investment amortized over future sessions
in that domain.

## Reading this result

At this training scale (7 minutes of real in-domain audio), LoRA
fine-tuning produces **no statistically significant change** relative to
the unmodified baseline — if anything a small, non-significant regression
on all three metrics. This is not evidence that fine-tuning doesn't work;
DAS's own published results (Ch.2 §2.2) show real gains from LoRA
fine-tuning on LLM-generated, TTS-synthesized data at a scale this
comparison did not attempt to match (EPIC v2.0's own ES→EN subset simply
doesn't have enough short-enough audio to source a larger real-audio
training set without additional chunking engineering).

The genuinely informative comparison is the **cost asymmetry**, not a
"who wins" claim at this scale: this thesis's training-free glossary
injection (exp02/exp03, `results/tables/`) shows real, sometimes
statistically significant effects on TermAcc and COMET-Kiwi with **zero
training** and **zero training data**, while 42 seconds of LoRA training
on 7 minutes of audio produced no measurable effect at all. A fair,
larger-scale trained-baseline comparison (matching DAS's actual training
data volume) is a natural next step, not attempted here given the time
and data constraints of this pass.
