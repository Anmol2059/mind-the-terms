# exp14 — LLM-as-judge semantic TermAcc: does exact-match undercount real correctness?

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
>
> **The semantic figures below are wrong, not merely superseded.** 0.8899
> (`fused_sugd_llm`) and 0.9029 (`fused_sugd_gemini`) were computed as
> (exact_hits + recovered) / 1934 and / 2234 — the inflated denominators. The
> honest grounded denominators are 1190 and 1622, and the recovered verdicts
> have to be re-partitioned into grounded and ungrounded before the numerator
> and denominator describe the same population. Corrected figures come from
> `experiments/exp14_llm_judge_semantic_termacc/rescore_grounded.py`
> (re-partition only — nothing re-decoded, nothing re-judged).
>
> **Corrected figures (run 2026-08-29):**
>
> | condition | exact (grounded) | semantic (grounded) | lift | was |
> | --- | --- | --- | --- | --- |
> | `fused_sugd_llm` | 983/1190 = 0.8261 | **1043/1190 = 0.8765** | +0.0504 | 0.8899 |
> | `fused_sugd_gemini` | 1381/1622 = 0.8514 | **1460/1622 = 0.9001** | +0.0487 | 0.9029 |
>
> **The qualitative conclusion survives the correction.** The absolute level
> drops (−0.0134 and −0.0027), but the *lift over exact-match* — the thing this
> experiment actually set out to measure — is +0.050 and +0.049, essentially
> the ~4.5–5 points claimed originally. Exact-match TermAcc really does
> undercount by about five points; it was the baseline it was being compared
> against that was wrong, not the effect.
>
> Of the 88 recovered occurrences, 28 (32%) were on *ungrounded* candidates for
> `fused_sugd_llm` and 9 (10%) for `fused_sugd_gemini` — tracking exp22's
> ungrounded rates (27.9% and 13.6%) closely, which is a consistency check on
> both corrections rather than a new finding.
>
> exp19 additionally found the judge's YES verdicts agree with an independent
> reading only 70% of the time (not the 9/10 claimed below), so even the
> corrected figure is an upper bound with a ~10–15% verdict-error rate.

Not one of the thesis's originally planned experiments. Motivated directly
by Chapter 1/3's own finding: EPIC's interpreter reference is a mediated,
paraphrased rendering, not a literal translation (a perfect literal MT of
the true Spanish transcript scores BLEU 3.73 against it). TermAcc, this
thesis's central metric, is occurrence-counted **exact-string** recall
against that same paraphrased reference. If interpreters routinely say the
same thing in different words — which Ch.3's own methodology argument
requires — an exact-match metric should systematically undercount real
correctness. This experiment tests that directly rather than assuming it.

## Method

Every genuine complete miss (a term that never appears in the system's
output at all — not merely mentioned fewer times than the reference, see
"a design bug caught before scaling up" below) from the thesis's actual
best downstream configuration (SUGD+LLM fusion + ranking + dynamic
injection, Ch.7 §7.4.4) was re-judged by an LLM (Gemini 3.6 Flash). The
judge sees only the system's own output sentence and the target term in
English — never the interpreter's reference sentence — and is asked
whether the output conveys that specific concept anywhere, in any wording.
It must quote the exact supporting span or answer NONE; an unsupported
"yes" is treated as untrustworthy and counted as still-a-miss.

No new ASR or MT decoding was needed — every output judged already existed
in this repo's results.

**A design bug caught before scaling up.** The first version of this
experiment judged every case where hit-count < occurrence-count in the
reference, which conflates two different things: a term genuinely absent
from the output, and a term present but mentioned fewer times than the
reference mentioned it (TermAcc is occurrence-counted, not binary
presence). Inspection of the first smoke batch showed several "misses"
whose Gemini-quoted span literally contained the exact term string
verbatim (e.g. term="meeting", h=1/n=2, and the output literally contained
the word "meeting") — judging those would have inflated the recovered-hit
rate on a population that was never really missed. Fixed to require
complete absence (h==0) before a case counts as a miss to judge.

**Validated with a second, independent judge before trusting the
mechanism.** 10 smoke-test cases were cross-checked by direct manual
reading (a second, human-equivalent judge), not just accepted from Gemini.
9/10 agreement. The one disagreement is real and stated plainly: term
"criticism" was judged HIT on the quoted span *"I doubt whether the
European Parliament has done its duty properly in this case"* — a whole
clause expressing doubt, with no actual word for criticism in it. This is
the LLM judge being generous on an abstract/rhetorical concept rather than
confirming a genuine paraphrase, and it is a known, stated limitation of
this method, not swept under the rug.

## Result

| | Score |
| --- | --- |
| Exact-match TermAcc (as reported elsewhere in this thesis) | 1633/1934 = **0.8444** |
| Miss cases judged | 99 (88 total missed occurrences) |
| Judged as semantically correct (recovered) | 74 cases / 88 occurrences |
| **Semantic-aware TermAcc** | 1721/1934 = **0.8899** |

A **4.5-point increase** on the thesis's central metric, applied to its
own best-performing configuration, from re-scoring outputs that already
existed — no new decoding.

## Reading this honestly

This does not replace TermAcc as the thesis's reported metric, and it is
not claimed as ground truth — an LLM judge is itself an imperfect,
unvalidated-against-large-scale-human-annotation measurement, and the
"criticism" case above shows a real, specific failure mode (over-crediting
abstract/rhetorical concepts with no literal lexical anchor). It is
reported as a second, complementary number, exactly matching the shape of
Luis's own real-time-interpreting suggestion (an LLM checking for errors
and identifying valid paraphrases) applied here to the evaluation side
rather than the injection side.

What it does support, directly: TermAcc as currently computed is a lower
bound, not the system's true performance, and the gap between the two
(4.5 points here) is large enough to matter for how confidently this
thesis's headline number should be stated. A follow-up worth doing before
this becomes a permanent second metric: validate the LLM judge itself
against a small human-annotated sample, and consider a stricter prompt
that specifically penalizes the abstract-concept-crediting failure mode
found here.

## Reproducibility

`experiments/exp14_llm_judge_semantic_termacc/run.py`. Judge model:
`gemini-3.6-flash` via the `google-genai` SDK (replacing the deprecated
`google-generativeai` package and the retired `gemini-2.0-flash` model
name, both found to be non-functional when first tried). API key in
`.env` (gitignored). Result:
`experiments/exp14_llm_judge_semantic_termacc/results/llm_judge_semantic_termacc_2026-08-28_10-17-48.json`
(full per-case judgments, quotes, and raw judge output included for
audit). Run 2026-08-28 ~10:06–10:17, ~5s/case, no GPU decoding, translation
of glossary terms to English reused the existing cached
`methods.cascade.nllb_mt.translate` path.
