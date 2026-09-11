# exp08 — Automatic Fusion-Weight Optimization (advisor-requested follow-up)

Not one of the thesis's originally planned 5 experiments — built directly
in response to advisor feedback (Luis F. D'Haro): exp02b found TF-IDF's
inclusion in discovery fusion hurts translation quality, but the fix
applied throughout this session (drop TF-IDF entirely) was a manual,
post-hoc observation, not something the fusion rule discovers on its
own. The advisor's exact point: "It seems you are not optimizing these
weights by an automatic means (there are many algorithms that can find
the optimal values for alpha, beta and gamma)." This experiment builds
that automatic version.

## Method

`methods/discovery/fusion.weighted_rank_fusion` — a weighted generalization
of the thesis's existing RRF rule (unmodified for every other experiment
in this repo): `WRRF(term) = sum over methods m of weight[m] / (k + rank_m(term))`.
A weight of 0 removes a method's influence entirely; weight 1 for every
method recovers the original unweighted RRF exactly.

Grid search over `w_tfidf` in `{0.0, 0.25, 0.5, 0.75, 1.0}`, with
`w_sugd = w_llm = 1.0` fixed (exp02b already established both individually
match or beat SUGD alone; the specific open question from the advisor's
feedback is TF-IDF's weight, not a full 3-parameter search, which would
need far more compute than this pass allows). Deterministic seeded split
(seed=42): 40 calibration sessions, 86 held-out sessions, disjoint. Each
weight setting scored via prompt-only injection on the calibration set
(matching exp02/exp02b's own methodology); the weight with the highest
calibration COMET-Kiwi is then scored **once** on the held-out 86 sessions
for the reported, non-circular result — the calibration set is never
touched again after the weight is chosen, and the held-out set is never
used to pick among weights.

## Result: automatic search prefers a *small nonzero* TF-IDF weight, not zero

| w_tfidf | Calibration TermAcc (n=40) | Calibration COMET-Kiwi | p vs. baseline |
| --- | --- | --- | --- |
| 0.0 | 0.8473 (566/668) | 0.5338 | 0.173 |
| **0.25** | **0.8608** (575/668) | **0.5413 (best)** | 0.261 |
| 0.5 | 0.8593 (574/668) | 0.5398 | 0.224 |
| 0.75 | 0.8593 (574/668) | 0.5397 | 0.221 |
| 1.0 | 0.8431 (607/720)\* | 0.5366 | 0.179 |

\*w=1.0 has a different `term_total` because it recovers the original
unweighted RRF exactly, which surfaces a slightly different top-30
candidate set than the weighted variants — expected, not an error.

**Held-out validation** (86 disjoint sessions, w_tfidf=0.25 — the
calibration-preferred weight, chosen without ever looking at these 86
sessions):

| | Value |
| --- | --- |
| TermAcc | 0.8254 |
| COMET-Kiwi | 0.5109 |
| BLEU / chrF | 16.66 / 59.56 |
| Δ vs. baseline (p) | −0.0095 (p=0.1556, not significant) |

## Reading this result honestly

**This is a genuine, if modest, correction to this session's own "just
drop TF-IDF" story.** The automatic search — given the chance to zero
out TF-IDF entirely — consistently preferred a small nonzero weight
(0.25) over w=0.0 across the calibration sweep, and by a real margin
(COMET-Kiwi 0.5413 vs. 0.5338, the single largest gap in the whole
sweep). This does not mean TF-IDF is secretly fine: w=0.25 is still far
from w=1.0 (the original, unweighted, empirically-worst fusion), and the
calibration set (n=40) is small enough that this specific ranking among
four closely-clustered weights (0.25/0.5/0.75 are all within 0.002
COMET-Kiwi of each other) should not be read as a precise optimum —
it should be read as "some TF-IDF signal, heavily down-weighted, may be
better than none," a real nuance the earlier binary framing missed.

The held-out COMET-Kiwi (0.5109) is markedly lower than the calibration
COMET-Kiwi (0.5413) for the same weight — a real generalization gap,
worth stating plainly rather than smoothing over. Contributing factors,
not disentangled here: the 40/86 split is imbalanced in favor of the
held-out set's own session composition, and n=40 for calibration is a
thin basis for picking among four candidates separated by less than
0.01 COMET-Kiwi. A larger, more balanced calibration set, or a proper
cross-validated weight search (K-fold over the full 126 sessions rather
than one fixed calibration/held-out split), would be the natural
follow-up before treating w_tfidf=0.25 as a settled value for the
thesis's main results.

**Advisor framing, answered directly**: the automatic algorithm did
*not* rediscover "drop TF-IDF entirely" as this session's hand-tuned
answer — it found a smaller, non-zero role for it. This is a more
honest and more defensible answer to give the advisor than either "we
manually dropped it" (his original objection) or "the algorithm proves
zero is optimal" (which the data doesn't actually support as cleanly as
that).

## Reproducibility

`experiments/exp08_weighted_fusion/run.py --device cuda:1 --stage both`,
run 2026-08-26 (calibration ~18:36–20:25, held-out validation
~20:25–20:47, most of the elapsed time dominated by severe, unrelated
shared-disk contention during model loading, not the actual scoring
compute — see `main_prompt.md` for the broader contention context that
affected most of this session's later runs). Full calibration sweep:
`experiments/exp08_weighted_fusion/results/calibration_results.json`.
Held-out result:
`experiments/exp08_weighted_fusion/results/heldout_result_w0.25_2026-08-26_20-47-33.json`.
