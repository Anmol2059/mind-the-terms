# exp11 — Graph-Routed Mixture-of-Experts for glossary injection: stopped early, real diagnosis, not a working router

> **Superseded metric — read with exp22.** Every TermAcc figure below is the
> pre-correction, *ungrounded* number. exp22 showed this population is inflated
> by candidates that never appear in the gold Spanish transcript: an
> already-English candidate survives es→en translation unchanged and then
> matches the English reference too easily. The corrected, grounded-only
> figures:
> - 0.8444 → **0.8261** (fused_sugd_llm)
>
> The correction **reorders the results table**, so
> comparisons made in this write-up may no longer hold. See
> `results/tables/exp22_grounded_rescore.md`. Kept as written for audit; the
> conclusions here are the ones drawn at the time, not the current ones.

Not one of the thesis's originally planned experiments — a new architecture
proposed this session: route each discovered glossary term to one of four
handling strategies (leave-alone, prompt-bias, logit-bias, verify-first via
round-trip escalation) via a small trained gate over frozen-NLLB term
embeddings, graph centrality (TextRank / Zha mutual reinforcement), and
round-trip divergence. Motivated directly by a real finding elsewhere in
this thesis: a fair baseline-vs-injected TermAcc comparison showed the
unmodified baseline sometimes recovers a discovered term *more* often than
the injected system does (SUGD+LLM+dynamic: 0.8563 baseline vs. 0.8444
injected) — naive uniform injection can displace an already-correct
answer, and a router that can choose to do nothing should be able to avoid
that specific failure.

**Whisper and NLLB stayed frozen throughout.** The only trained component
was the gate itself — a small multinomial logistic regression / ridge
regression over ~13 cheap per-term features.

## Why the labels had to be measured from scratch

The plan assumed the ranking stage (`methods/ranking/comet_kiwi_delta.py`,
used in exp03/exp04c/exp07/exp08) had been accumulating (term → measured
downstream impact) labels across the session. **Verified directly: it had
not.** `exp03_ranking/run.py` uses per-term deltas only to reorder a
prompt and discards them; `exp04_injection_ablation/score_dynamic.py`
persists only aggregate `n_prompt_tier`/`n_logit_tier` counts, never a
term string or score. No result JSON in this repo contained a per-term
label before this experiment. `experiments/exp11_graph_moe/measure_expert_deltas.py`
was built to measure and persist them for the first time — this is the
one genuinely reusable artifact this experiment produced regardless of
its own outcome.

## Real bugs found and fixed while building the measurement (before any label was trusted)

1. **Whisper's 448-position decoder budget.** `prompt_ids` share this
   budget with the generated output; the repo's usual `max_new_tokens=440`
   crashes outright once any prompt is attached. Fixed by computing
   `max_new_tokens` from the actual prompt length.
2. **Prompt over-slicing.** An early defensive
   `seq = seq[len(prompt_ids):]` deleted the first N words of every
   prompted transcript. Verified directly against the installed
   transformers version: `generate(prompt_ids=...)` already excludes the
   prompt from its returned sequence. Left unfixed, this would have
   silently corrupted every measured `delta_prompt` label.
3. **Backend-confounded deltas.** Deltas were initially measured against
   exp01's faster-whisper baseline while this experiment's own arms decode
   via `transformers` — a constant per-session backend offset contaminated
   every delta. Caught by a smoke test where injection provably changed
   nothing yet every term still returned an identical non-zero delta
   (+0.00297). Fixed with a per-session own-backend no-injection baseline.
4. **sklearn binary-classifier coefficient mislabeling**, caught by a
   synthetic test with a planted, known routing rule: with two classes,
   `coef_` returns one row belonging to `classes_[1]`, and naively zipping
   it against the class list attaches every coefficient to the wrong
   expert with the sign flipped.

## The result: the underlying measurement is noise, not the router design

60 of 126 sessions were labeled (360 term records, spanning the full
9s–1512s session-duration range) before a permutation test settled the
question. Shuffling which measured delta belongs to which term — destroying
any real term-to-outcome association while preserving the value
distribution — produced the **same or higher** apparent "oracle headroom"
(the benefit of routing each term to its best measured expert) as the real,
unshuffled data:

| | Oracle headroom (mean of max(0, δ_prompt, δ_logit)) |
| --- | --- |
| Real data | +0.008139 |
| Shuffled (500×) | +0.008444 ± 0.000095 |

The real oracle sits *below* the shuffled null's mean. Splitting by session
duration confirmed this is not a small-sample artifact of the shorter,
earlier-measured sessions: the long-session half (which had barely started
measuring) showed the same null result (z=+0.76 vs. shuffled), and the
short-session half showed a significant *negative* deviation from the null
(z=−5.15) — consistent with the measurement being actively unreliable at
this session length, not merely underpowered. Session-level variance
dominates: **70% of `delta_prompt`'s variance is between sessions, not
between terms within a session** — the whole-session COMET-Kiwi rescore
used to derive a per-term label is swamped by session-level decoding
instability, a known artifact already documented in this thesis's own
tau/beta calibration (Ch.6 §6.3.2).

Two follow-up gating ideas were tested at zero additional GPU cost, reusing
already-published corpus-level results (exp04c's per-session record,
recomputed to recover session-level COMET-Kiwi deltas since the original
scoring script never persisted them either) and the same permutation-test
discipline:

| Gating idea | Signal found? |
| --- | --- |
| Per-term routing (this experiment) | None — real R² below the permutation null |
| Per-session gating (duration, baseline quality, candidate count, SUGD entropy/disagreement) | None — 5-fold CV R² negative at every regularization strength tried; strongest univariate correlation 0.12 |
| Per-session gating (graph shape: max centrality, centrality concentration, edge density, mean co-occurrence) | None — 5-fold CV R² negative; strongest univariate correlation 0.15 |

Three different feature families, two different granularities, the same
negative result each time — the bottleneck is the measurement's resolution,
not a fixable property of any particular router architecture tried.

## Why the run was stopped rather than completed

Continuing Stage A to the full 126 sessions could not have changed this
conclusion: the negative result was confirmed on both halves of the
session-duration distribution independently, and the remaining unmeasured
sessions were, if anything, the longer ones — exactly where the noise
problem is worst. Completing measurement, training a gate on it, and
running the full 126-session Stage C would have cost several more hours of
GPU time to produce a router that a permutation test had already shown
could not outperform doing nothing. Stopped at 60/126 sessions (2026-08-27
~16:47), GPUs freed, labels preserved.

## What survives, and what a future attempt would need to do differently

The frozen-NLLB embedding module and the graph-centrality module both
independently validated cleanly (translation-pair cosine 0.910 vs.
unrelated-pair 0.457; TextRank and Zha mutual-reinforcement both correctly
rank a synthetic session's central term top and its incidental term
bottom) — these are reusable regardless of the routing outcome. What does
not survive is measuring per-term impact via single-pass, whole-session
COMET-Kiwi rescoring. A future attempt at learned per-term routing would
need either (a) a locally-windowed rescoring signal (rescore only the
sentence/clause containing the term, not the whole session, to raise the
term-signal-to-session-noise ratio) or (b) an intrinsic, non-downstream
signal such as the ASR model's own token-level log-probability shift for
the term under biasing — neither implemented or tested here.

## Reproducibility

`experiments/exp11_graph_moe/measure_expert_deltas.py` (Stage A, the
measurement — partially run, 60/126 sessions),
`experiments/exp11_graph_moe/train_gate.py` (Stage B, includes the
permutation test and the classifier/regression router comparison),
`experiments/exp11_graph_moe/score_moe.py` (Stage C, never run against
real data — the stop decision was made before this stage). Labels:
`experiments/exp11_graph_moe/results/expert_deltas_fused_sugd_llm_PARTIAL60_2026-08-27_16-47-48.json`.
New modules, all independently validated: `methods/embeddings/nllb_term_embeddings.py`,
`methods/graph/term_graph.py`, `methods/routing/{roundtrip,moe_gate,moe_apply}.py`.
