# exp22 — Grounded re-score: the ungrounded-term bug inflated TermAcc *and changed the ranking of conditions*

Follow-up to exp19 Objection 6, raised by a peer session asking whether
exp12/exp13 fully accounted for the untranslated-English-terms bug.
**They did not.** exp12/exp13 treated it as an *injection* problem. It is
also a *metric* problem, and correcting it reorders Chapter 7's results.

## The mechanism

`score_dynamic.py` translates each glossary term es→en and scores TermAcc
against that translated list. A candidate that is **already English**
(`turkey` rather than `Turquía`) passes through es→en translation roughly
unchanged, and then matches the English interpreter reference *more easily
than a genuinely translated Spanish term would*. Ungrounded candidates
therefore inflate the metric.

The contamination concentrates exactly where it matters — RRF fusion
promotes LLM-proposed (English-prone) terms toward the top, and the top-6
is what gets ranked, injected **and scored**:

| Glossary | ungrounded, all candidates | ungrounded, **top-6** |
| --- | --- | --- |
| `fused_sugd_llm` (Ch.7 headline) | 27.9% | **48.3%** |
| `ragm` | 53.1% | 31.6% |
| `fused_sugd_gemini` | 13.6% | 25.8% |
| `fused_sugd_llm_roundtrip` | 22.3% | 24.9% |

## Result: every reported TermAcc is inflated

Identical system outputs; TermAcc recomputed with the term list restricted
to candidates that genuinely appear in the session's gold Spanish
transcript. No re-decoding — only the metric's term population changes.

| Condition | Reported | **Corrected** | Δ |
| --- | --- | --- | --- |
| `fused_sugd_gemini` (exp15) | 0.8635 | **0.8514** | −0.0121 |
| `ragm` (exp07) | 0.8469 | **0.8352** | −0.0117 |
| `sugd` alone (exp04b) | 0.8524 | **0.8277** | −0.0247 |
| `fused_sugd_llm` (Ch.7 headline) | 0.8444 | **0.8261** | −0.0183 |
| `fused_sugd_claude` (exp15) | 0.8465 | **0.8216** | −0.0248 |
| `fused` 3-method (exp04) | 0.8087 | **0.7810** | −0.0278 |
| `fused_sugd_llm_roundtrip` (exp09) | 0.8169 | **0.7758** | −0.0410 |

Every condition is inflated, by **1.2 to 4.1 points**.

## The important part: the ranking changes

Conditions are inflated by *different* amounts, proportional to how
ungrounded their injected top-6 is. So the correction is not a uniform
shift — it **reorders the results table**:

| Rank | As reported | **Corrected** |
| --- | --- | --- |
| 1 | `fused_sugd_gemini` (0.8635) | `fused_sugd_gemini` (0.8514) |
| 2 | `sugd` alone (0.8524) | **`ragm` (0.8352)** ↑ |
| 3 | `fused_sugd_claude` (0.8465) | `sugd` alone (0.8277) ↓ |
| 4 | `ragm` (0.8469) | `fused_sugd_llm` (0.8261) |
| 5 | `fused_sugd_llm` (0.8444) | **`fused_sugd_claude` (0.8216)** ↓↓ |

**`ragm` rises from 4th to 2nd on TermAcc.** exp07 reported RAGM as a
negative result; on the corrected metric it is the second-best condition
tested for terminology accuracy. That does not fully rehabilitate it — its
COMET-Kiwi remains the lowest of any dynamic-policy condition, and exp19
already showed its "significant quality cost" claim does not survive FDR
correction — but **the TermAcc half of exp07's negative conclusion was
partly an artifact of the metric bug**, and Chapter 7 should say so.

`fused_sugd_claude` falls from 3rd to 5th, and `sugd` alone from 2nd to
3rd.

## What survives, and what strengthens

**exp15's conclusion strengthens.** `fused_sugd_gemini` remains 1st, and
its lead over `fused_sugd_llm` *widens* from +0.0191 (reported) to
**+0.0253** (corrected) — the older configuration was benefiting more from
the inflation. Gemini's glossary is both better *and* less contaminated
(13.6% vs 27.9% ungrounded), so it wins on the honest metric by more than
on the inflated one.

**exp09's negative result strengthens.** `fused_sugd_llm_roundtrip` is the
most inflated condition (−0.0410); corrected, its regression against
SUGD+LLM is larger, not smaller. Its conclusion holds a fortiori.

## Recommendation for the thesis

Report **grounded-only TermAcc as the primary metric** throughout Chapter
7, with the inflated figures noted once as superseded. This is a
metric-definition fix requiring no re-decoding, it is strictly more
honest, and — as shown above — it changes which conditions the thesis
should describe as better than which. Continuing to report the inflated
numbers would mean publishing a results ordering that the corrected metric
does not support.

A deeper fix for future work, not attempted here: add a translation and
grounding-verification step to `load_glossary_terms` so ungrounded
candidates never enter either the injection or the metric in the first
place (exp13 built the glossary-side half of this for one condition).

## Reproducibility

`experiments/exp22_grounded_rescore/rescore.py` (one pass over all seven
conditions; reuses cached NLLB term translations; no ASR decoding).
Results:
`experiments/exp22_grounded_rescore/results/grounded_rescore_2026-08-29_16-52-59.json`.
Grounding criterion — every token of the candidate appears in the
session's gold Spanish source transcript, accent- and case-normalized —
is the same one used in exp12, exp13, exp19 and exp20.
