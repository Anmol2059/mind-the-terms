# ⚠️ CORRECTION (not retraction) — method was flawed, result replicates

**Status, settled 2026-08-29 on full-corpus data.** This experiment had a
real methodological bug, but its finding survives correct re-measurement.
Read both parts.

**The bug (real).** `methods/discovery/acoustic/acoustic_confusability.py`
passes whole audio to `model.generate()` with no 30-second chunking, so
Whisper silently truncates to its native window — the failure mode
`main_prompt.md` documents in bold with four prior occurrences; this was a
fifth. Measured effect: **66.7 words/session analyzed instead of 370.8**
under correct chunking, i.e. roughly 18% of each session.

**The finding (survives).** exp18 re-measured the identical signal with
correct 30-second chunking across all 126 sessions — 5× more words, 580
errors instead of 118 — with identical label cleaning:

| | words/session | attention-entropy AUC | n errors |
| --- | --- | --- | --- |
| exp16 (truncated decode) | 66.7 | 0.572 | 118 |
| **exp18 (correct chunking)** | **370.8** | **0.577** | **580** |

**The two agree closely.** Cross-attention entropy is a weak but genuine
word-level error signal, and that conclusion is robust to the decoding bug.

**A retraction was posted here earlier and was itself wrong.** It cited an
AUC of 0.497 for the corrected measurement — but that figure was computed
against only the 34 of 126 exp18 sessions that had completed at that
moment, not the full corpus. Retracting on partial data was a mistake;
this correction supersedes it.

**What genuinely does not survive**: the specific numbers below
(p<0.0001, d=0.29, AUC=0.576) were computed on truncated audio and should
be cited from exp18 instead, which measures the same quantity properly on
the full corpus. And exp18 shows this signal is by far the *weakest* of
four confidence signals compared head-to-head (decoder entropy reaches
AUC 0.918), so it is not useful as a standalone detector.

Superseded for all citation purposes by
`results/tables/exp18_word_error_detection.md`. Original text below,
unaltered.

---

# exp16 — Acoustic confusability: a discovery signal read directly from audio, not text

Not one of the thesis's originally planned experiments. Every discovery
signal elsewhere in this thesis reads either the decoded TEXT (TF-IDF,
LLM-proposal) or the decoding TOKEN-PROBABILITY distribution (SUGD's
entropy and multi-sample disagreement) or downstream translation
consistency (round-trip, exp09). None of them look at whether the AUDIO
ITSELF was acoustically clear at the moment a word was produced. This
experiment builds and validates a signal that does: the entropy of
Whisper's own decoder-to-encoder cross-attention at each generated token,
i.e. how spread out (vs. sharply localized) the model's "where in the
audio am I hearing this" attention was when it wrote that word.

## Method

`methods/discovery/acoustic/acoustic_confusability.py`: one greedy decode
per session with `output_attentions=True`, cross-attention averaged over
all decoder layers and heads, normalized Shannon entropy over encoder
frames per generated token, grouped into words using the same token-to-
word grouping SUGD already uses (`_group_tokens_into_words`). Cost: one
decode, identical to the baseline transcription already computed
everywhere in this repo -- no extra sampling, no second model.

**A real bug found before any result was trustworthy**: the default
`sdpa` attention backend cannot return attention weights at all;
`output_attentions=True` was silently accepted and produced `None`,
surfacing later as an opaque `'NoneType' object is not subscriptable`
deep inside `generate()`'s postprocessing rather than a clear error.
Fixed by loading the model with `attn_implementation="eager"`, the only
backend that actually computes and returns cross-attentions.

## Validation, same discipline as exp12 applied to every other signal

A plausible-sounding mechanism is not evidence. Decoded words were
aligned against EPIC's gold Spanish transcript (difflib, same convention
SUGD's own disagreement scoring uses) across all 126 sessions, splitting
every generated word into "correct" (matches gold) or "wrong" (a genuine
transcription error) and testing whether the two groups' acoustic-
confusability scores actually differ.

## Result: real, statistically decisive, modest in size

| | n | mean acoustic confusability |
| --- | --- | --- |
| Correct words | 7,401 | 0.552 |
| Wrong words (genuine ASR errors) | 263 (3.4% error rate) | 0.560 |

- Permutation test (5,000 resamples): **p < 0.0001**
- Effect size: **Cohen's d = 0.29** (small-to-modest)
- Separability: **AUC-style P(wrong word scores higher than a random correct word) = 0.576**

The signal is real -- not noise, not an artifact of a handful of extreme
cases, confirmed against 7,664 real words with a decisive p-value. It is
also honestly modest: an AUC of 0.576 is barely better than chance (0.5)
as a standalone classifier. This is a genuinely different result from
several of tonight's other findings -- not "no signal" (exp11's
permutation test showed exactly that for per-term COMET-Kiwi deltas) and
not "strong signal" -- a real, validated, but weak effect.

**Qualitative check, consistent with the quantitative one**: on the very
first smoke-tested session, the two highest-confusability words were
"Osland" and "Gebhardt" -- both proper names, and "Osland" is the actual,
already-known mis-transcription of "Oostlander" that this thesis's
Bradbourn/Bradburn-style worked examples elsewhere already discuss.

## Reading this honestly

Not recommended as a standalone discovery method given the modest AUC --
it would need to flag far too many false positives to catch most real
errors on its own. Its more defensible role is as one additional FEATURE
alongside SUGD (a genuinely independent signal: attention geometry rather
than output-probability distribution), not a replacement for it. Worth
testing directly: does combining acoustic confusability with SUGD's
entropy/disagreement improve on either alone? Not attempted here --
a natural, well-motivated next step, not a promise this thesis has made.

## Reproducibility

`methods/discovery/acoustic/acoustic_confusability.py` (the signal),
`experiments/exp16_acoustic_confusability/validate.py` (the validation,
sharded across both GPUs, ~6-9s/session). Results:
`experiments/exp16_acoustic_confusability/results/acoustic_validation_full126.json`
(full per-word scores and correctness labels, all 126 sessions -- reusable
for any follow-up combining this with other signals). Run 2026-08-28
~14:47-14:54, no crashes, no contention (both GPUs free at launch time).
