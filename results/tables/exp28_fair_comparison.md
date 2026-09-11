# exp28 — The fair before/after the thesis's headline never had

**This experiment invalidates the thesis's most-quoted number and replaces it.**
No re-decoding: every system output was already cached, so only the metric's
term population changes. Same discipline as exp22.

## The defect

`TermAcc 0.020 → 0.85` is not a before/after. The two numbers use different
term lists: `0.020` an undocumented oracle list that predates this repository,
`0.85` each condition's *own discovered glossary*. Switching from an
independent list to the system's own proposals accounts for the gap before
adaptation does anything.

exp11 saw the symptom once (baseline 0.8563 vs injected 0.8444 on one shared
glossary). exp12 explained the mechanism (ASR already 92–99% correct on the
proposed terms). Neither was turned into a correction of the headline.

## Part A — same glossary, baseline vs adapted, paired session bootstrap

Both columns scored against the identical grounded top-6 glossary.

| condition | baseline | adapted | delta | 95% CI | p |
| --- | --- | --- | --- | --- | --- |
| sugd alone | 0.8442 | 0.8312 | −0.0130 | [−0.0358, +0.0087] | 0.285 |
| fused (3-method) | 0.8902 | 0.8663 | **−0.0240** | [−0.0482, −0.0038] | **0.023** |
| fused_sugd_llm | 0.8320 | 0.8280 | −0.0040 | [−0.0231, +0.0173] | 0.750 |
| fused_sugd_gemini | 0.8369 | 0.8273 | −0.0096 | [−0.0341, +0.0165] | 0.490 |
| fused_sugd_claude | 0.8500 | 0.8400 | −0.0100 | [−0.0334, +0.0123] | 0.439 |
| ragm | 0.8561 | 0.8469 | −0.0092 | [−0.0236, +0.0054] | 0.271 |
| fused_sugd_llm_roundtrip | 0.7793 | 0.7793 | +0.0000 | [−0.0331, +0.0345] | 1.000 |

**No condition improves.** Six trend negative, one is exactly zero, and the
only significant result is a condition getting worse.

**Second finding, equally important:** the unadapted baseline ranges from
**0.7793 to 0.8902** across these glossaries — an 11-point spread with no
system difference at all. Cross-condition TermAcc rankings in Ch.7, including
the corrected exp22 table, compare conditions at different difficulty levels.

## Part C — an independent, discovery-blind oracle glossary

Built from the gold Spanish transcript alone: tokens ≥5 characters,
alphabetic, not in a parliamentary-register stoplist, corpus document
frequency ≤5%, ranked by rarity. **No discovery method's output is consulted.**
738 terms, 5.9/session, e.g. `Gebhardt, Oostlander, Turquía, adhesión,
minorías, Copenhague, ejército, Napoletano, minidebate`.

**This is a new construction, not a recovery of the original 0.020 list.**

| condition | TermAcc | delta vs baseline | p |
| --- | --- | --- | --- |
| **BASELINE (no adaptation)** | **0.7828** (209/267) | — | — |
| fused (3-method) | 0.7528 | −0.0300 | 0.110 |
| fused_sugd_gemini | 0.7453 | −0.0375 | 0.0060 |
| ragm | 0.7453 | −0.0375 | 0.0002 |
| sugd alone | 0.7416 | −0.0412 | 0.0086 |
| fused_sugd_llm_roundtrip | 0.7416 | −0.0412 | 0.0006 |
| fused_sugd_llm | 0.7378 | −0.0449 | 0.0012 |
| fused_sugd_claude | 0.7378 | −0.0449 | 0.0040 |

**Every adapted condition is significantly worse than doing nothing**, six of
seven surviving even a conservative correction.

### The independent list is not itself inflated

The obvious objection is that this list has exp22's disease in reverse —
proper names passing through translation unchanged and matching too easily.
Checked directly:

- **3.1%** of terms (23/738) translate to a string identical to the source,
  against **48.3%** ungrounded in the thesis's former headline glossary.
- Proper-noun-like terms are 86/738 (12%) and score **0.5000**, *below* the
  common-word terms' **0.8082**. They are the hard cases, not free hits.

## What this means

1. **The `0.020 → 0.85` framing must go.** On a defensible independent list
   the unadapted baseline is **0.78**, not 0.02. The original figure is not
   reproducible by this construction and its own construction is unknown.
2. **The adaptation pipeline does not improve terminology recall.** It is
   neutral-to-harmful on its own glossaries and significantly harmful on an
   independent one, consistent with exp12's mechanism: the ASR was already
   right, so injection can only displace correct answers.
3. **Cross-condition rankings are unsafe** until every condition is scored on
   one common list (Part B, not yet run).

## Honest limits

- Part C rests on **267 term-occurrences** across 126 sessions (~2.1 each).
  The paired bootstrap accounts for this, but it is a small sample.
- The oracle construction is one defensible choice among several. A different
  df threshold or stoplist would give a different list. It is reproducible
  and discovery-blind, which the original was not, but it is not canonical.
- COMET-Kiwi, BLEU and chrF are unaffected by any of this; only TermAcc
  depends on the term population.

## Reproducibility

`experiments/exp28_fair_comparison/run.py` (CPU only, ~2 min),
`translate_oracle.py` (GPU, one-off, extends the shared translation cache).
Inputs are the cached outputs in `experiments/exp01_baseline/results/` and
`experiments/exp04_injection_ablation/results/`.
