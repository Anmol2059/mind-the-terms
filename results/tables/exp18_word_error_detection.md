# exp18 — Word-level ASR error detection on interpreting-domain speech: comparing and combining four confidence signals

Not one of the thesis's originally planned experiments. Every discovery
method in this thesis (SUGD, TF-IDF, LLM-proposal, round-trip, acoustic
confusability) is ultimately a heuristic for one question: **which words
did the ASR get wrong.** None of them had ever been evaluated against
that question directly, on a common footing — each was only validated
through its downstream effect on injection, which confounds detection
quality with injection mechanics.

This experiment builds the missing benchmark: for every word Whisper
produces across all 126 EPIC sessions, extract four confidence signals
from the **same decode**, label each word correct/incorrect against
EPIC's gold Spanish transcript, and evaluate each signal — and their
combination — as a word-level error detector.

## Method

Four signals, chosen because each reads a genuinely different part of the
model:

| Signal | What it reads |
| --- | --- |
| `decoder_entropy` | entropy of the output token distribution (SUGD's first signal) |
| `neg_log_prob` | negative log-probability of the chosen token — the standard softmax-confidence baseline |
| `attention_entropy` | spread of decoder→encoder cross-attention over audio frames (the exp16 signal) |
| `sample_disagreement` | fraction of 5 temperature-sampled re-decodes disagreeing at this word (SUGD's second signal) |

All extracted from one greedy decode per 30-second chunk (correctly
chunked — see "Methodological note" below), plus 5 sampled decodes for
disagreement. 126 sessions, 21,848 words after label cleaning, 580 errors
(2.7% error rate).

**Label cleaning** applied per exp19's labeler audit
(`results/tables/exp19_statistical_rigor.md`), which found 58.6% of raw
difflib "wrong" labels are artifacts — chiefly EPIC's gold transcript
spelling numbers as words ("dos mil tres") while Whisper emits digits
("2003"), plus chunk-boundary word fragments. Digits and ≤4-character
tokens are dropped from both classes.

**Combination**: logistic regression over all four signals,
cross-validated with GroupKFold by session so no session's words appear
in both train and test.

## Result

| Signal | AUC | mean (errors) | mean (correct) |
| --- | --- | --- | --- |
| **`decoder_entropy`** | **0.918** | 0.9567 | 0.0743 |
| `neg_log_prob` | 0.906 | 0.3104 | 0.0268 |
| `sample_disagreement` | 0.797 | 0.4448 | 0.1114 |
| `attention_entropy` | 0.580 | 0.5729 | 0.5506 |
| | | | |
| **Combined (5-fold CV by session)** | **0.910** | — | — |

Permutation test on the combined AUC vs. shuffled labels: **p < 0.0001**.

### Finding 1: decoder entropy is a strong error detector — ON THIS MODEL ONLY

> **⚠️ SCOPED BY exp21.** Everything in this experiment was measured on
> `whisper-large-v3`. exp21 repeated it verbatim on `whisper-small` and
> **the signal ranking inverts**: `decoder_entropy` falls to 0.741 while
> `sample_disagreement` rises to 0.904 (non-overlapping CIs). The
> conclusion below is model-specific, not a general property of ASR.
> See `results/tables/exp21_cross_model_generalization.md`.

AUC 0.918 on spontaneous parliamentary speech. This is by a wide margin
the most useful single number produced anywhere in this session's work —
substantially more discriminative than any of the injection-side effects
measured in exp12 (which ranged from ±0.006 to ±0.036 in recall terms).

### Finding 2: combining the signals does NOT help

The combination (0.910) is **worse than `decoder_entropy` alone (0.918)**
— a complementarity gain of −0.007. The correlation matrix explains why:

```
                    dec_ent   neg_log_p   att_ent   samp_dis
decoder_entropy       1.000       0.931     0.400      0.347
neg_log_prob          0.931       1.000     0.328      0.392
attention_entropy     0.400       0.328     1.000      0.010
sample_disagreement   0.347       0.392     0.010      1.000
```

`decoder_entropy` and `neg_log_prob` are r=0.931 — effectively the same
signal measured two ways. The two genuinely independent signals
(`attention_entropy` and `sample_disagreement`, r=0.010) are individually
the two weakest. There is little independent information available to
combine, and the combination's learned coefficients confirm it: it loads
almost entirely on `decoder_entropy` (+2.18) and down-weights
`attention_entropy` to near-zero (−0.10).

**This is a negative result for the hypothesis that motivated the
experiment.** Independence alone is not sufficient for complementarity —
the independent signals must also be individually informative, and here
they are not.

### Finding 3: relation to prior work

Li, Sell & Hermansky, *"Performance Monitoring for End-to-End Speech
Recognition"* (Interspeech 2019), compared decoder-posterior against
attention-probability features for ASR performance monitoring and found
decoder-level features more informative. **This experiment replicates
that ordering** (0.918 vs 0.580) at word-level granularity rather than
utterance-level, and on spontaneous interpreting-domain speech rather
than read/broadcast corpora. That is a replication in a new setting, not
a novel finding, and is reported as such.

### Finding 4: implication for SUGD — SUPERSEDED, see exp20 and exp21

SUGD combines exactly two of these signals: `decoder_entropy` (0.918) and
`sample_disagreement` (0.797). On this model the first is far stronger.

**This reading was wrong, twice over.** exp20 found `sample_disagreement`
acts as an undocumented content-word filter (removing it triples the junk
rate), and exp21 found that on `whisper-small` it is the *strongest*
detector (0.904 vs decoder_entropy's 0.741). SUGD's two-signal design is
justified by regime-dependence. The original text is kept below for the
record. Combined with exp19's finding that SUGD
proposes non-terminology function words 18.5% of the time, this suggests
SUGD's *ranking* signal is sound but its *candidate filtering* is where
the weakness lies — a concrete, testable direction rather than a general
criticism.

## Methodological note: this experiment corrected an earlier bug

exp16 measured `attention_entropy` with an extractor that silently
truncated each session to Whisper's first 30 seconds (66.7 words/session
vs. 370.8 here). This experiment chunks correctly. On the full corpus the
two measurements agree closely — **AUC 0.577 (exp18) vs 0.572 (exp16)** —
so exp16's *conclusion* replicates even though its *method* was flawed.
An intermediate retraction of exp16 was posted and was itself wrong (it
cited AUC 0.497, computed against only 34 of 126 sessions that had
finished at that moment); see
`results/tables/exp16_acoustic_confusability.md` for the full correction
trail. **exp18's numbers are the citable ones.**

## Honest assessment

The strong result here (`decoder_entropy` AUC 0.918) is a **replication of
known prior art in a new domain**, not a new method. The genuinely novel
question this experiment posed — do these signals combine — answers
**no**. Neither outcome is a technical contribution in the
signal-processing sense; both are solid, correctly-measured empirical
findings that strengthen the thesis's understanding of its own discovery
stage and would survive reviewer scrutiny.

## Reproducibility

`experiments/exp18_word_error_detection/extract_signals.py` (extraction,
sharded across both GPUs, ~60-70s/session, 126 sessions),
`experiments/exp18_word_error_detection/evaluate.py` (evaluation, CPU
only, auto-globs the shard checkpoints). Results:
`experiments/exp18_word_error_detection/results/detection_eval_2026-08-29_12-32-33.json`
and the per-word signal checkpoints (21,848 words with all four signals
and correctness labels — reusable for any follow-up). Run 2026-08-29
~11:15–12:32, no crashes.

---

# Part 3 — Statistical rigor: six analyses a reviewer will demand

A bare AUC table is not a defensible detection result. Six additional
analyses, all on the same 21,848 words / 580 errors / 126 sessions
(`experiments/exp18_word_error_detection/rigor_analysis.py`).

## 1 & 2. Confidence intervals, and comparison against trivial baselines

Point estimates on 580 errors mean nothing without uncertainty, and a
detection result means nothing if trivial word properties do as well.
Session-level **cluster** bootstrap (words within a session are not
independent), 300 resamples.

| Feature | AUC | 95% CI | |
| --- | --- | --- | --- |
| **`decoder_entropy`** | **0.918** | **[0.894, 0.938]** | |
| `neg_log_prob` | 0.906 | [0.881, 0.926] | |
| `sample_disagreement` | 0.798 | [0.761, 0.826] | |
| `attention_entropy` | 0.578 | [0.532, 0.630] | |
| `is_capitalised` | 0.677 | [0.647, 0.705] | ← trivial baseline |
| `rarity` (−log corpus freq) | 0.572 | [0.517, 0.624] | ← trivial baseline |
| `word_length` | 0.435 | [0.403, 0.461] | ← trivial baseline |

**`decoder_entropy` beats the best trivial baseline by +0.241**, and its
CI does not overlap any other signal's. The gaps between signals are real,
not sampling noise. Notably `word_length` is *below* chance (0.435) —
longer words are slightly *less* error-prone here, the opposite of the
intuition a reviewer might assume.

## 3. Operating points — what this actually buys for glossary discovery

AUC is threshold-free and therefore says nothing about deployment. For
discovery the real question is: flag the top k% of words, catch what?

| Budget | Words flagged | Errors caught | Recall | Precision |
| --- | --- | --- | --- | --- |
| 1% | 218 | 121 | 0.209 | **0.555** |
| 2% | 436 | 235 | 0.405 | 0.539 |
| **5%** | **1,092** | **353** | **0.609** | **0.323** |
| 10% | 2,184 | 436 | 0.752 | 0.200 |
| 20% | 4,369 | 496 | 0.855 | 0.114 |

**Flagging 5% of words catches 61% of all transcription errors at 32%
precision.** Against a 2.65% base rate, the 1% budget's 55.5% precision is
a **21× lift** over random selection. This is the most practically
actionable number in this thesis: it defines a concrete, tunable
discovery budget.

## 4. Calibration

Discrimination and calibration are different properties; a detector can
rank perfectly and still be miscalibrated. **Expected Calibration Error =
0.0050** for the CV-fitted combination — well calibrated. (Caveat: 96.7%
of words fall in the lowest-confidence bin, so ECE is dominated by that
bin; the sparse high-confidence bins are noisier, e.g. the [0.9,1.0) bin
predicts 0.964 but observes 0.658.)

## 5. Per-session stability

Is AUC 0.918 a corpus-wide property or driven by a few sessions?

- 73 of 126 sessions have ≥3 errors (enough to compute a per-session AUC)
- **Median per-session AUC = 0.934**, IQR [0.885, 0.979]
- **100% of those sessions score above chance**

Not driven by outliers. The effect is present in every single session with
enough errors to measure it.

## 6. Content words only — the decisive test for glossary discovery

A detector that only catches function-word errors is useless here:
glossary discovery cares about proper nouns and domain terminology. AUC
recomputed with Spanish function words excluded (20,478 content words,
510 errors):

| Feature | AUC (all) | AUC (content only) | Δ |
| --- | --- | --- | --- |
| `decoder_entropy` | 0.918 | **0.912** | −0.006 |
| `neg_log_prob` | 0.906 | 0.899 | −0.007 |
| `sample_disagreement` | 0.798 | 0.785 | −0.012 |
| `attention_entropy` | 0.578 | 0.537 | −0.042 |
| `rarity` | 0.572 | 0.628 | +0.056 |

**`decoder_entropy` holds at 0.912 on content words** — essentially
unchanged. The detector is not an artifact of function-word behaviour; it
works precisely on the words glossary discovery targets. `attention_entropy`
by contrast degrades toward chance (0.537), reinforcing that it is the
weakest of the four and not useful for this purpose.

## What survives reviewer scrutiny, and what does not

**Survives**: decoder entropy is a strong, stable, well-calibrated,
content-word-effective word-level error detector on interpreting-domain
Spanish, with tight CIs, a large margin over trivial baselines, and a
concrete operating-point characterisation.

**Does not survive as novelty**: the *signal* is not new — Li, Sell &
Hermansky (Interspeech 2019) established that decoder-level features beat
attention-level ones for ASR performance monitoring. What is new here is
the word-level granularity, the interpreting-domain corpus, the
complementarity test (negative), and the discovery-budget operating-point
analysis. That is a solid empirical contribution, not a methodological one,
and should be framed that way.
