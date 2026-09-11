# exp19 — Statistical and methodological rigor audit: answering five reviewer-level objections

Not an experiment in the usual sense. This is a self-audit, run in the
voice of a skeptical senior reviewer, against the thesis's own accumulated
results. Five specific objections were identified as the ones most likely
to be raised, and four of the five are answered here with concrete
computation; the fifth is partially answered and its blocker stated.

Every finding below is uncomfortable for some previously-reported claim in
this thesis. They are reported anyway, in full, because a reviewer will
find them if we do not.

---

## Objection 1: Circular evaluation — an LLM proposes the terms, a related LLM judges the outcome

exp15 uses Gemini to propose candidate terms; exp14 then uses Gemini to
judge whether the system's output conveyed those terms. The 90.3%
semantic-aware TermAcc headline rests on that self-referential loop, with
only a 10-case manual spot-check (9/10 agreement) behind it.

**What was done**: 20 of Gemini's 84 YES verdicts on `fused_sugd_gemini`
were re-judged independently by Claude (Opus 5) — a different model family,
different vendor, no shared weights with the judge under audit. Full
per-case verdicts in
`experiments/exp19_statistical_rigor/results/independent_judge_audit.json`.

**Result — the earlier 9/10 spot-check was an over-estimate:**

| Independent verdict on Gemini's YES calls | n / 20 |
| --- | --- |
| Agree | 14 (70%) |
| Borderline | 3 (15%) |
| **Disagree** | **2 (10%)** |
| Unverifiable from the stored output | 1 (5%) |

**70% clear agreement, not 90%.** The two disagreements are informative,
not random: `fish` → judged satisfied by "cod" (a hyponym, i.e. semantic
narrowing, not a paraphrase), and `criticism` → judged satisfied by the
clause *"I doubt whether the European Parliament has done its duty
properly"* — the same abstract-concept over-crediting failure mode that
was already flagged in exp14's own write-up, now confirmed to persist at
scale rather than being a one-off.

**Implication**: the semantic-aware TermAcc figures — **0.8765 / 0.9001** after the exp22 grounded correction (originally reported as 0.8899 / 0.9029; see `results/tables/exp14_llm_judge_semantic_termacc.md`) — should
be read as **upper bounds with roughly a 10-15% verdict-error rate**, not
as point estimates. They remain useful as evidence that exact-match
undercounts, but they are not defensible as precise numbers without human
annotation.

**A second, unplanned finding from the same audit**: 6 of the 20 audited
"terms" are not domain terminology at all — `to do`, `of the european`,
`different`, `common`, `the debate`. This prompted Objection 4's audit
below and turned out to be the more serious problem.

---

## Objection 2: Dozens of significance tests, no multiple-comparisons correction

Across exp02–exp17 this thesis reports **39 independent paired-bootstrap
significance tests**, each judged against an uncorrected α=0.05. At that
threshold, ~2 false positives are expected by chance alone even if no
effect existed anywhere. No correction was ever applied, and the majority
of the tests are exploratory (chosen after seeing prior results) rather
than pre-registered.

**What was done**: all 39 tests collected and Benjamini-Hochberg FDR
correction applied at q=0.05
(`experiments/exp19_statistical_rigor/fdr_correction.py`).

| | count |
| --- | --- |
| Tests in the family | 39 |
| Significant uncorrected (p<0.05) | 15 |
| **Surviving BH-FDR at q=0.05** | **11** |
| Expected false positives if nothing were real | ~2.0 |

**Four previously-reported significant findings do NOT survive correction:**

| Experiment | Claim | p | Status |
| --- | --- | --- | --- |
| exp07 | RAGM has a significant quality cost vs. baseline | 0.0190 | **does not survive** |
| exp12 | `sugd` logit-biasing significantly hurts ASR | 0.0156 | **does not survive** |
| exp12 | `fused_sugd_llm_roundtrip` prompt significantly hurts | 0.0288 | **does not survive** |
| exp12 | `ragm` logit-biasing significantly hurts | 0.0482 | **does not survive** |

exp07's write-up currently leans on "the only condition with a
statistically significant quality cost" as a headline framing. **That
claim does not survive correction and should be softened** to "the largest
observed cost, not distinguishable from chance once multiple comparisons
are accounted for."

**What does survive** (and is therefore stronger than before, because it
now carries a corrected guarantee): TF-IDF's ASR-side prompt gain
(p<0.0001), WER-proxy ranking's cost (p=0.0001), SUGD+TF-IDF's cost
(p=0.0038), and — importantly for the newest result —
**`fused_sugd_gemini`'s ASR-side prompt gain (p=0.0052) survives FDR
correction.**

*(The exp16 acoustic-confusability entry in the family of 39 also
survived FDR. Its underlying measurement was computed on truncated audio,
but exp18's correctly-chunked re-measurement reproduces it closely
(AUC 0.577 vs 0.572), so it stands as a survivor — with exp18 as the
citable source rather than exp16.)*

---

## Objection 3: Hyperparameters calibrated on a small in-distribution probe, never held-out validated

τ=0.01 and β=100 were chosen from a single 26-session probe drawn from the
same 126-session pool later used for reporting — calibration leakage, and
a reviewer will name it as such.

**What was done**: proper 5-fold cross-validation over the 360 persisted
per-term measured deltas (from exp11's label collection), selecting τ on
training folds only and scoring on held-out folds.

| Procedure | Held-out realized delta |
| --- | --- |
| Thesis's fixed τ=0.01 | −0.00770 ± 0.00291 |
| **τ selected by proper CV** | **−0.00157 ± 0.00483** |

**Cross-validation selected τ=0.1 in all five folds, never τ=0.01** — and
the realized-delta curve is monotonic in τ across the entire tested range:

```
  τ=0.01  →  −0.00770   (68/360 terms routed to logit-biasing)
  τ=0.05  →  −0.00426   (16/360)
  τ=0.10  →  −0.00157   ( 1/360)
  τ=0.20  →  −0.00128   ( 0/360)   ← optimum
  τ=∞     →  −0.00128   ( 0/360)   ← "never logit-bias"
```

**The optimum is τ=∞: never route anything to logit-biasing at all.** This
independently corroborates exp12's finding from a completely different
direction — there, logit-biasing failed to show a single positive effect
across 10 glossaries scored against gold transcripts; here, an optimizer
given free choice of threshold converges on switching it off entirely.

**Implication**: the thesis's calibrated τ=0.01 is not merely
under-validated, it is measurably worse than a properly cross-validated
choice, and the dynamic policy's logit tier may not be earning its place.

---

## Objection 4: The correctness labeler itself was never validated

exp12/exp16/exp17 all decide "correct vs. wrong" by difflib token
alignment against EPIC's gold Spanish transcript. That labeler is
load-bearing for several statistical claims and had never been checked
against human judgment.

**What was done**: all 263 words the labeler marked WRONG in exp16 were
categorized by failure type.

| Category | n | % | Example |
| --- | --- | --- | --- |
| Plausibly genuine ASR error | 109 | 41.4% | `Oslander` (for "Oostlander"), `Paten`, `reporter` |
| Short fragment (chunk-boundary word split) | 60 | 22.8% | `mini`, `Ob`, `Mer`, `Parl` |
| Digit-vs-words formatting | 57 | 21.7% | `2003`, `165.000`, `12.` |
| Alignment slippage (word present elsewhere) | 35 | 13.3% | `de`, `del`, `se` |
| Hyphenation | 2 | 0.8% | `co-decisión` |

**58.6% of "errors" are labeler artifacts, not ASR errors.** The largest
single cause is a formatting mismatch nobody accounted for: EPIC's gold
transcript spells numbers as words ("dos mil tres") while Whisper emits
digits ("2003"), so every number in the corpus is scored as a
transcription error.

**Does exp16's finding survive a cleaned label set?** Re-running the
acoustic-confusability validation with digit-formatting and ≤4-character
fragments excluded from both classes gave p=0.0014, d=0.313, AUC=0.590 —
apparently surviving and slightly strengthening.

**⚠️ Caveat on the data this re-test used.** exp16's extractor silently
truncated every session to Whisper's first 30 seconds (66.7 words/session
vs. 370.8 under correct chunking), so both the original result and this
cleaned re-test were computed on ~18% of the corpus. exp18 subsequently
re-measured the same signal with correct chunking on the full corpus and
obtained **AUC=0.577 vs exp16's 0.572** — the finding replicates, the
method was flawed. Cite exp18's numbers, not exp16's. See
`results/tables/exp16_acoustic_confusability.md`.

The labeler audit above (58.6% artifact rate, and its category breakdown)
is unaffected — it is a property of the difflib labeling procedure itself
and was independently reconfirmed on exp18's correctly-chunked data,
where the same cleaning is applied by default.

---

## Objection 5: The LLM-discovery comparison is not a controlled ablation

exp15 compares Gemini vs. Claude vs. Qwen as discovery methods, but
Claude's proposals came from manual reading of *80-word truncated*
transcripts with no scripted grounding pipeline, while Gemini's were
scripted against *full* transcripts with automated grounding repair. Three
variables (model, context length, automation) are confounded in one number.

**Partially addressed — an unplanned finding emerged that is more
important than the original comparison.** Auditing term quality across
every glossary in the repo with a Spanish/English function-word stoplist:

| Glossary | terms | junk-term rate |
| --- | --- | --- |
| `claude_proposal` | 206 | **0.5%** |
| `gemini_proposal` | 1238 | **0.6%** |
| `llm_proposal` (Qwen) | 700 | 2.3% |
| `tfidf` | 2520 | 2.6% |
| `roundtrip` | 2135 | 4.0% |
| **`sugd`** | 2474 | **18.5% (worst)** |
| `ragm` | 3760 | 16.4% |
| all `fused_sugd_*` variants | — | 9.2–15.6% |

**SUGD — this thesis's own novel discovery method — proposes function
words and non-terminology as "domain terms" 18.5% of the time**, the worst
rate of any method tested, and that junk propagates into every fused
glossary built on it (9–16%). All three LLM-based proposal methods are an
order of magnitude cleaner.

This is a substantive, previously undocumented quality problem in the
thesis's central discovery contribution, and it plausibly explains part of
why LLM-proposal-based fusions consistently outperform SUGD-heavy ones
across exp02b, exp15, and exp12.

**What remains unaddressed**: the controlled model-vs-model comparison
still needs Claude's proposals regenerated from full transcripts through
the identical scripted grounding pipeline Gemini used. **Blocker**: no
Anthropic API key is available in this environment, so the pipeline cannot
be scripted for Claude the way it was for Gemini; a manual redo would still
leave "manual vs. scripted" confounded. This is stated as an open
limitation rather than papered over.

---

## Objection 6 (found after the original five): ungrounded terms inflate TermAcc itself

Raised by a peer session reviewing the exp12/exp13 ungrounded-term finding:
is the untranslated-English-terms bug fully accounted for, or does it
still contaminate reported numbers?

**It contaminates the metric, not just the injection.** exp12/exp13
treated this as an *injection* problem — English strings like `turkey`
being fed into a Spanish Whisper prompt where they cannot help. But
`score_dynamic.py` also translates every glossary term es→en and scores
**TermAcc against that translated list**. An already-English candidate
passes through that translation roughly unchanged and then matches the
English interpreter reference *more easily than a genuinely translated
Spanish term would* — inflating the metric.

The contamination is concentrated exactly where it does most damage:

| Glossary | ungrounded, all candidates | ungrounded, **top-6 (ranked + injected + scored)** |
| --- | --- | --- |
| `fused_sugd_llm` (thesis headline) | 27.9% | **48.3%** |
| `fused_sugd_gemini` | 13.6% | 25.8% |
| `ragm` | 53.1% | 31.6% |
| `fused_sugd_llm_roundtrip` | 22.3% | 24.9% |

RRF fusion promotes LLM-proposed terms — the ones most likely to be
English — toward the top, so the injected-and-scored top-6 is far more
contaminated than the candidate pool as a whole.

**Measured effect on the headline numbers**, recomputing TermAcc over the
identical system outputs but restricting the term list to grounded terms
only:

| Condition | TermAcc as reported | TermAcc, grounded terms only | Δ |
| --- | --- | --- | --- |
| `fused_sugd_llm` | 0.8444 | **0.8261** | **−0.0183** |
| `fused_sugd_gemini` | 0.8635 | **0.8514** | **−0.0121** |

**Both headline numbers are inflated by roughly 1.2–1.8 points.**

**What survives**: the *ranking* is preserved and in fact strengthens.
`fused_sugd_gemini`'s lead over `fused_sugd_llm` widens from +0.0191
(as reported) to **+0.0253** on grounded terms only — exp15's conclusion
holds and is better supported after correction, because the older config
was benefiting more from the inflation.

**What this means for the thesis**: every TermAcc figure computed with an
LLM-derived glossary is inflated by this mechanism, to a degree
proportional to that glossary's ungrounded rate. The honest options are
(a) report grounded-only TermAcc as the primary number, or (b) report the
existing number with an explicit disclosure of the inflation and its
measured size. **Option (a) is preferable** — it is a metric-definition
fix, needs no re-decoding (the system outputs are unchanged), and costs
only a re-scoring pass.

**Not yet done**: re-scoring the remaining conditions (exp07 RAGM, exp09
roundtrip fusion, exp04/exp04b, and the SUGD-only conditions) on
grounded-only terms. Those numbers are all affected in the same direction
and should be recomputed before any of them is cited as final.

---

## Summary for the thesis

| Objection | Status | Cost to existing claims |
| --- | --- | --- |
| 1. Circular LLM evaluation | Answered (70% independent agreement) | Semantic TermAcc → upper bound, not point estimate |
| 2. No multiple-comparisons correction | Answered (BH-FDR over 39 tests) | 4 significant findings lost, incl. exp07's headline |
| 3. Calibration leakage | Answered (5-fold CV) | τ=0.01 shown suboptimal; optimum is "never logit-bias" |
| 4. Unvalidated labeler | Answered (263-case audit + re-test) | 58.6% artifact rate found; exp16 survives cleaning |
| 5. Confounded LLM ablation | Partial (blocked on API access) | SUGD's 18.5% junk-term rate found instead |

Three of tonight's headline results survive this audit intact and are now
better supported than before: **`fused_sugd_gemini`'s ASR-side gain
(FDR-corrected, p=0.0052)**, **acoustic confusability (survives label
cleaning, d=0.31)**, and **TF-IDF's ASR-side prompt gain (p<0.0001)**.
Several older claims are weaker than the thesis currently states them.

## Reproducibility

`experiments/exp19_statistical_rigor/fdr_correction.py` (Objection 2, with
all 39 tests transcribed and tagged planned/exploratory);
`experiments/exp19_statistical_rigor/results/independent_judge_audit.json`
(Objection 1, full per-case verdicts);
`experiments/exp19_statistical_rigor/results/fdr_correction.json`.
Objections 3–5 computed inline over
`experiments/exp11_graph_moe/results/expert_deltas_fused_sugd_llm_PARTIAL60_*.json`,
`experiments/exp16_acoustic_confusability/results/acoustic_validation_full126.json`,
and `data/glossaries/discovered/*/`. No GPU required for any of exp19.
