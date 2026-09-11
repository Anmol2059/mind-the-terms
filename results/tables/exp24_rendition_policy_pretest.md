# exp24 (PRE-TEST) — Is the interpreter's rendition decision predictable? **No.**

**Verdict: STOP.** Do not build the rendition-policy layer on these features.
Cost: ~40 minutes, CPU only, no decoding. Four architectures in this repo were
built without a pre-test and all four failed; this is the fifth idea and the
first one killed before the build.

## The motivating measurement (this part stands)

Measured over all 126 EPIC sessions, from data already on disk:

| | value |
| --- | --- |
| interpreter output / source length (median) | **0.945** |
| content words of the cascade's output present in the reference | **~59%** |
| content words with no lexical counterpart | **40.3%** |

Output length is at near-parity with the source, so this is **not compression
by volume** — the interpreter is *re-expressing*, not dropping wholesale. Yet
40% of content words have no lexical match. Every metric in this thesis
currently charges that entire 40% to the system, and it demonstrably contains
legitimate interpreter re-expression (exp14 recovered ~5 points of exactly that
with an LLM judge).

**This decomposition is a real, unexploited gap and is worth writing up on its
own.** What follows is only the test of whether it can be *predicted*.

## The proposed architecture (not built)

A rendition-policy layer: predict per source span what a professional
interpreter will do with it (RENDER / RE-EXPRESS / OMIT), treat that as an
explicit latent variable, and use it both to score conditioned on the policy
and to decide when terminology support is worth surfacing. The appeal was that
it would explain exp12's null result — injection may have had no headroom
because it was applied *uniformly* rather than at the moments where the
interpreter is under load.

## Pre-registered criteria, fixed before running

- cross-validated AUC < 0.65 → stop
- AUC > 0.75 → build
- 0.65–0.75 → weak; proceed only if the speech-rate mechanism is clean
- **and, binding regardless:** must beat a trivial lexical-prior baseline

## Result

Label: content word of the system's English output has no exact lexical match
in the interpreter reference (n = 22,543 words, 126 sessions, 40.3% positive).
The label deliberately merges genuine omission, re-expression, and MT error —
if the *combined* label is not predictable, the finer three-way distinction
certainly is not, and the architecture dies for a tenth of the cost.

Features are source-side only; the reference builds the label and is never a
feature.

| model | AUC | 95% CI |
| --- | --- | --- |
| source-feature model (5-fold, grouped by session) | 0.743 | [0.732, 0.759] |
| **trivial lexical prior** (no interpreter modeling at all) | **0.722** | [0.709, 0.739] |
| **gain from modeling the decision** | **+0.021** | CIs overlap |

The trivial baseline is the per-word-type empirical absence rate, estimated
leave-session-out. It knows nothing about the utterance, the speaker, the
speech rate, or position — only how often each word type historically fails to
appear in *some* reference.

**Almost all of the apparent predictability is word frequency.** Rare words
are rare in the reference too. That is a property of lexical matching, not a
decision anyone made.

## Why the individual features looked promising and were not

| feature | AUC | reading |
| --- | --- | --- |
| `rarity` | 0.697 | rare words "dropped" — but rare words are rare everywhere |
| `repeat_count` | 0.299 (inverted → 0.701) | repeated words survive — but repetition gives more chances to match |
| `is_first_occurrence` | 0.626 | same artifact, opposite sign |
| `speech_rate` | 0.532 | the mechanism the architecture claimed — barely above chance |

The two strongest features are both **matching artifacts**: a word appearing
five times has five chances to hit the reference. Neither is evidence of a
rendition decision.

The claimed mechanism also failed its own check. Absence rate by speaker
speech-rate quartile: 35.6% → 39.9% → 39.7% → 44.8%. A 9-point spread from
slowest to fastest, but **not monotone** (Q2 ≈ Q3), and `speech_rate` carries a
near-zero coefficient once utterance duration and length are in the model.
Cognitive load may still be real; this data does not show it.

## What would revive this, and what it would cost

The label is the weak point: "no exact lexical match" cannot distinguish
re-expression from omission, which is precisely the distinction the
architecture needs. A fair retest needs semantic alignment, not string
matching.

Bounded next step, if it is ever worth it: LLM-judge a **stratified sample of
~2,000 content words** into RE-EXPRESSED / OMITTED / MT-ERROR — enough to
estimate predictability to about ±0.03 AUC — and re-run this script against the
three-way label with the same trivial baseline as control. exp14's judge
pipeline already exists and exp19 already measured its reliability (70% clear
agreement, which must be carried as a caveat).

**Pre-registered in advance for that retest: it must beat the trivial baseline
by a margin with non-overlapping CIs.** +0.02 is not a finding.

Do not build the layer first. That is what cost this repo four architectures.

## Reproducibility

`experiments/exp24_rendition_policy/pretest.py` — CPU-only, no GPU, no API.
Session-grouped 5-fold CV, session-cluster bootstrap CIs (300 resamples),
permutation test vs shuffled labels (p < 0.0001 — the model is not fitting
noise, it is fitting word frequency, which is a different problem).
Result: `experiments/exp24_rendition_policy/results/pretest_2026-08-29_18-48-26.json`
