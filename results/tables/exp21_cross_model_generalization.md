# exp21 — Cross-model generalization: the best confidence signal inverts with ASR scale

The last standing reviewer objection against exp18 was the most basic one:
**every result was measured on a single ASR system.** A detection result on one
model says nothing about whether the signal is a property of speech recognition
or a property of `whisper-large-v3`.

This experiment repeats exp18's word-level error-detection benchmark verbatim
across the **full Whisper scale ladder** — `tiny` (39M), `base` (74M), `small`
(244M), `medium` (769M), `large-v3` (1.55B) — identical pipeline, identical 30s
chunking, identical exp19 label cleaning, all 126 EPIC sessions per model.
**The result overturns exp18's central conclusion.**

Reproduce: `experiments/exp21_cross_model_generalization/analyze.py`
(CPU-only; consumes exp18's extracted signals, no decoding). Session-cluster
bootstrap 95% CIs, 300 resamples, seed 0.

## Corpus

| model | params | sessions | words | errors | error rate |
| --- | --- | --- | --- | --- | --- |
| `whisper-tiny` | 39M | 126 | 28,746 | 9,608 | 33.42% |
| `whisper-base` | 74M | 126 | 26,488 | 6,163 | 23.27% |
| `whisper-small` | 244M | 126 | 24,381 | 2,481 | 10.18% |
| `whisper-medium` | 769M | 126 | 21,283 | 1,925 | 9.04% |
| `whisper-large-v3` | 1.55B | 126 | 21,848 | 580 | 2.65% |

## Result: the ranking inverts, at one specific point

| Signal | tiny | base | small | medium | large-v3 |
| --- | --- | --- | --- | --- | --- |
| `decoder_entropy` | 0.533 [.454,.636] | 0.619 [.560,.723] | 0.743 [.675,.819] | 0.855 [.813,.898] | **0.918** [.895,.938] |
| `neg_log_prob` | 0.467 [.402,.562] | 0.532 [.456,.646] | 0.687 [.619,.765] | 0.820 [.770,.864] | 0.906 [.883,.925] |
| `attention_entropy` | 0.306 [.246,.389] | 0.310 [.247,.353] | 0.303 [.253,.370] | 0.216 [.166,.320] | 0.579 [.532,.632] |
| `sample_disagreement` | **0.931** [.907,.943] | **0.934** [.897,.950] | **0.905** [.862,.928] | **0.926** [.871,.947] | 0.797 [.769,.827] |

`decoder_entropy` rises **monotonically** across all five scales
(0.533 → 0.619 → 0.743 → 0.855 → 0.918), with the tiny/large-v3 endpoints far
apart and non-overlapping. That is the clean half of the finding.

## What the 5-point curve corrects about the 2-point version

Two claims made when only `small` and `large-v3` had been measured do **not**
survive the full ladder, and are corrected here rather than quietly kept.

**1. `sample_disagreement` is not monotone — it is flat, then collapses.**
0.931, 0.934, 0.905, 0.926, then 0.797. Four models agree within noise; only
`large-v3` breaks. The earlier "monotonic in both directions with a clean
crossover" reading was an artifact of having exactly two points, where any two
values are trivially monotone. The honest description is: *`decoder_entropy`
improves smoothly with scale while `sample_disagreement` holds flat, and they
cross once, between `medium` and `large-v3`.*

**2. The crossover is not resolved at 769M.** On `medium` the two signals'
CIs **overlap** (0.855 [.813,.898] vs 0.926 [.871,.947]). 4 of 5 models show a
non-overlapping ordering; `medium` is genuinely ambiguous and is reported as
such. The inversion is a single well-localized crossing near the top of the
ladder, not a gradual rotation across it.

Neither correction weakens the headline — the inversion is real, with
non-overlapping CIs at both ends — but it changes the mechanism being claimed,
and the mechanism is what a reviewer will interrogate.

## Finding 1: exp18's headline is model-specific

exp18 concluded "`decoder_entropy` is a strong word-level error detector (AUC
0.918)". That holds **only for large-v3**. At 244M it is 0.743 and is beaten
decisively by `sample_disagreement` (0.905); at 39M it is 0.533, i.e. barely
above chance. Any claim in this thesis of the form "signal X is the best error
detector" must be **scoped to a specific ASR model**.

Interpretation: entropy is a *calibration* signal, and calibration is a
property strong models have and weak ones do not. A 33%-error model's output
distribution is diffuse almost everywhere, so its entropy separates nothing.
Sampling disagreement asks a different question — does the model commit to the
same word under perturbation — which stays informative precisely where
calibration has failed.

## Finding 2: `attention_entropy` is anti-predictive below large-v3

At 0.306 / 0.310 / 0.303 / 0.216 it is not weak, it is **inverted**: on
`medium`, flipping its sign gives AUC 0.784. Only on `large-v3` (0.579) does it
sit near chance. exp16 abandoned acoustic confusability on large-v3 evidence
alone, where the signal looks merely useless; across the ladder it carries real
information with the opposite sign. Not pursued here, and flagged as
unexplained rather than explained away.

## Finding 3: fusion helps weak models and hurts the strong one

5-fold, grouped by session, vs the best single signal for that model:

| model | best single | fused | gain |
| --- | --- | --- | --- |
| tiny | `sample_disagreement` (0.931) | 0.940 | +0.009 |
| base | `sample_disagreement` (0.934) | 0.943 | +0.009 |
| small | `sample_disagreement` (0.905) | 0.939 | **+0.034** |
| medium | `sample_disagreement` (0.926) | 0.954 | **+0.029** |
| large-v3 | `decoder_entropy` (0.918) | 0.909 | **−0.010** |

Where one signal already dominates (large-v3), fusion only adds variance. Where
no signal dominates, the signals are complementary and fusion pays. This
vindicates SUGD's original two-signal design on exactly the model class SUGD
was meant for, and is a second, independent argument against exp20's
simplification to a single signal.

## Finding 4: rank normalization rescues transfer to the inverted model

Fit the fused detector on one model, score another. Diagonal entries are
same-model cross-validated and are **not** transfer.

**Raw signal values:**

| fit ↓ / score → | tiny | base | small | medium | large-v3 |
| --- | --- | --- | --- | --- | --- |
| tiny | 0.940\* | 0.946 | 0.930 | 0.947 | 0.767 |
| base | 0.941 | 0.943\* | 0.933 | 0.948 | 0.767 |
| small | 0.925 | 0.936 | 0.939\* | 0.954 | **0.746** |
| medium | 0.912 | 0.927 | 0.939 | 0.954\* | 0.783 |
| large-v3 | **0.694** | 0.783 | 0.872 | 0.924 | 0.907\* |

**Per-model rank normalization** (each signal replaced by its rank percentile
within that model's own decode — scale-free, and computable from unlabelled
audio, so this stays deployable rather than oracle):

| fit ↓ / score → | tiny | base | small | medium | large-v3 |
| --- | --- | --- | --- | --- | --- |
| tiny | 0.945\* | 0.953 | 0.926 | 0.943 | 0.837 |
| base | 0.944 | 0.950\* | 0.932 | 0.947 | 0.854 |
| small | 0.920 | 0.940 | 0.938\* | 0.957 | **0.874** |
| medium | 0.870 | 0.903 | 0.925 | 0.960\* | 0.879 |
| large-v3 | **0.740** | 0.840 | 0.866 | 0.907 | 0.919\* |

Mean off-diagonal: 0.879 → 0.898 (+0.019). **That average is misleading and
should not be the reported number.** Split by whether the inverted model is
involved:

| pairs | n | raw | rank-normalized | Δ |
| --- | --- | --- | --- | --- |
| **score → large-v3** | 4 | 0.766 | **0.861** | **+0.095** |
| fit → large-v3 | 4 | 0.818 | 0.838 | +0.020 |
| large-v3 not involved | 12 | 0.937 | 0.930 | **−0.006** |

Rank normalization is **not a general improvement**. It specifically rescues
transfer onto the one model whose signal ordering is inverted — where raw
transfer degrades to 0.746–0.783 — and costs a small amount everywhere else.
Stated as "rank normalization improves cross-model transfer" it is an
overclaim; stated as "raw decision boundaries do not survive a scale gap large
enough to invert the signal ranking, and ranks do" it is exactly what the data
shows.

The worst raw cell, `large-v3` → `tiny` at **0.694**, is the practically
important one: label errors once on the model you can afford to run carefully,
deploy the detector on the cheap model you actually ship. Raw transfer loses
0.21 AUC doing that; ranks recover a third of it (0.740) and no more. That
residual is the honest limit of this fix.

## Finding 5: errors are bursty — and a graph DOES help, on weak models

The previously-uncited "11× lag-1 lift" is now **verified and reproducible**
(`experiments/exp25_graph_error_detection/graph_detect.py`): 11.15 on
`large-v3`. The conclusion drawn from it — "a GNN is not justified for error
detection" — does **not** survive the scale ladder.

| model | error rate | lag-1 lift | lexical lift | per-word | + graph | paired gain |
| --- | --- | --- | --- | --- | --- | --- |
| tiny | 33.42% | 2.30 | 2.79 | 0.9401 | 0.9474 | **+0.0080** [+0.0018,+0.0164] |
| base | 23.27% | 3.29 | 3.92 | 0.9422 | 0.9510 | **+0.0083** [+0.0005,+0.0150] |
| small | 10.18% | 6.49 | 8.02 | 0.9389 | 0.9444 | **+0.0063** [+0.0001,+0.0129] |
| medium | 8.85% | 8.25 | 9.51 | 0.9551 | 0.9552 | -0.0002 (n.s.) |
| large-v3 | 2.65% | 11.15 | 12.07 | 0.9079 | 0.9140 | +0.0060 (n.s.) |

Graph features give a **statistically significant gain on the three weakest
models** (paired session-cluster CI excluding zero) and none on `medium` or
`large-v3`. The original "no benefit" measurement was taken on `large-v3`
alone — the one model where it happens to be true, and the model exp21 shows
is atypical.

**Two honest qualifications, both of which matter:**

1. **The raw lift figures are a base-rate artifact.** Lift is bounded above by
   1/P(error), so `tiny` cannot exceed 2.99 and `large-v3` can reach 37.7. As
   a fraction of its own ceiling, `tiny` clusters at 77% and `large-v3` at 30%.
   Clustering is therefore **stronger** on weak models, not weaker — the
   opposite of what the raw column suggests. Do not report the raw lifts as a
   scale trend.
2. **The gain is small.** +0.008 AUC is real but not by itself an architecture
   contribution, and a reviewer will say so. What it establishes is that the
   door is open, not that the room is full.

**The design lead is the LEXICAL edge, not the temporal one.** At every single
scale, same-word-type consistency out-lifts temporal adjacency (2.79>2.30,
3.92>3.29, 8.02>6.49, 9.51>8.25, 12.07>11.15). When Whisper fails on a word
type it fails on it *consistently within the session* — which is precisely the
behaviour of rare domain terminology, and precisely what SUGD was trying to
detect. That is the bridge between this thesis's error-detection work and its
glossary work, and neither half has used it.

## Scope and limits

- One language pair (es→en), one domain (European Parliament), one corpus.
  Whether the crossing point sits at 1.55B or at some other scale in another
  setting is untested.
- One model family. The confound between *scale* and *Whisper-specific
  training* is not separable here; a same-scale non-Whisper model would be
  needed and was not run.
- `medium` and `large-v3` differ in error rate by 3.4× (9.04% vs 2.65%) but
  only 2× in parameters. Error rate, not parameter count, may be the variable
  that actually governs the crossover — this data cannot distinguish them, and
  the parameter-count framing should not be over-read.
