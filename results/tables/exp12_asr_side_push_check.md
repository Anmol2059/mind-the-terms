# exp12 — Does glossary injection improve ASR itself? A direct, gold-transcript-referenced check

Not one of the thesis's originally planned experiments, and not a follow-up
to any single prior result — a new kind of check this thesis has never
run. Every existing measurement of injection quality (TermAcc, COMET-Kiwi
delta, exp02–exp09's whole family of results) is taken at the very end of
the cascade, scored against the English interpreter's reference. Chapter 3
already shows that reference is a genuine confound: a perfect, literal
machine translation of the true Spanish transcript — no ASR, no noise at
all — scores BLEU 3.73 against the interpreter, because professional
simultaneous interpretation paraphrases, compresses, and omits by design.
So every prior "did injection help" number conflates three separate
questions: did Whisper transcribe the term correctly, did NLLB translate
it the way the interpreter would have, and did the interpreter happen to
use that word at all. This experiment isolates the first question only.

## Method

For each of the 126 sessions, three Spanish ASR transcripts: baseline (no
injection), prompt-biased, and logit-biased (weight 1.5), all scored
directly against EPIC's own human-annotated Spanish source transcript
(`source_transcript_file`) — no translation, no COMET, no interpreter
reference anywhere in this check. Occurrence-counted recall (the same
underlying matcher `TermAcc` uses), computed separately for **grounded**
terms (candidate strings that genuinely appear as a token in the spoken
Spanish) and **ungrounded** terms (candidates that do not — see below).
Significance via the thesis's standard paired bootstrap (10,000 resamples,
session-grouped), following the existing convention throughout Ch.7.

Run across all 9 discovery-method glossaries used anywhere in this
thesis: `sugd`, `tfidf`, `llm_proposal`, `fused`, `fused_sugd_tfidf`,
`fused_sugd_llm` (the thesis's actual best-performing configuration, Ch.7
§7.4.4), `roundtrip` (exp09's new signal), `ragm` (exp07), and
`fused_sugd_llm_roundtrip` (exp09's fusion). Top-6 ranked candidates per
session, matching the compute-budget scope already used throughout Ch.6/7.

## A real bug found while building this, not previously documented

Checked directly: `score.py`'s `load_glossary_terms` performs no
translation step before injecting a candidate into the Spanish Whisper
prompt or logit bias. Across the 9 glossaries, between 0% and **51%** of
candidate terms are not the actual spoken Spanish at all — literal English
words ("turkey" for "Turquía", "democracy", "parliament"), or malformed
underscore-joined strings ("medio_ambiente", "human_rights_defense").
Worst in `llm_proposal` (51%) and `fused_sugd_llm` (47%, the thesis's
headline configuration) — best in `tfidf` (0%, since TF-IDF extracts
literal n-grams from the transcript by construction) and `roundtrip` (3%,
for the same reason). This has silently affected every LLM-proposal- and
roundtrip-fusion-derived result in the thesis to date. One concrete,
visible side effect observed directly (not merely inferred): on one
session, a malformed injected term missing its accent ("dialogo politico"
instead of "diálogo político") was followed by the ASR output dropping
accents throughout the *rest* of that transcript's orthography too — the
problem is not confined to the injected term itself.

Prompt-biasing was confirmed to be genuinely functioning (not a silent
no-op): spot-checked directly against real decoded output, injected
prompts visibly change word choice, punctuation, and in one case corrected
a real mis-transcription ("Patel" → "Paten", matching the injected term).

## Result

**Full table, sorted by baseline grounded-term recall (n=126 sessions each):**

| Glossary | Baseline | Prompt Δ | Prompt p | Logit Δ | Logit p | % ungrounded |
| --- | --- | --- | --- | --- | --- | --- |
| tfidf | 0.8769 | **+0.0296** | **<0.0001** | −0.0244 | 0.0140 | 0% |
| fused_sugd_tfidf | 0.9187 | **+0.0097** | **0.0110** | −0.0158 | 0.1404 | 21% |
| fused (3-method) | 0.9392 | +0.0046 | 0.3798 | −0.0151 | 0.1040 | 20% |
| **fused_sugd_llm (thesis headline)** | **0.9569** | +0.0000 | 1.0674 | −0.0066 | 0.6268 | 47% |
| llm_proposal | 0.9672 | +0.0039 | 0.7952 | −0.0154 | 0.2498 | 51% |
| fused_sugd_llm_roundtrip | 0.9672 | **−0.0075** | **0.0288** | −0.0084 | 0.5142 | 24% |
| ragm | 0.9708 | −0.0022 | 0.4828 | **−0.0232** | **0.0482** | 31% |
| sugd | 0.9756 | −0.0039 | 0.4098 | **−0.0206** | **0.0156** | 41% |
| roundtrip | 0.9935 | −0.0026 | 0.2702 | **−0.0362** | **<0.0001** | 3% |

Bold = statistically significant at p<0.05.

## Reading this honestly

**Two consistent patterns, and one exception that is reported rather than smoothed away.**

1. **Prompt-biasing shows a real, significant gain only at the two lowest
   baselines** (tfidf, fused_sugd_tfidf — both TF-IDF-derived, both under
   92% baseline). As baseline accuracy rises past roughly 94–95%, the
   effect flattens to null and, in one case, turns significantly negative
   (`fused_sugd_llm_roundtrip`, p=0.029). This is not a perfectly clean
   monotonic law — it is reported as the dominant pattern with one
   documented exception, not as a universal rule.
2. **Logit-biasing never shows a positive effect in any of the 9
   glossaries.** It ranges from statistically indistinguishable from zero
   (fused, fused_sugd_llm, fused_sugd_llm_roundtrip) to significantly
   harmful (tfidf, ragm, sugd, roundtrip), and the harm tends to be larger
   at higher baselines — consistent with there being more already-correct
   output for a forceful mechanism to disrupt, and nothing broken left for
   it to fix.

**Why this matters beyond exp12 itself.** The thesis's headline
configuration (`fused_sugd_llm`, Ch.7 §7.4.4, TermAcc 0.8444, COMET-Kiwi
0.5267 against the interpreter) shows **zero measurable ASR-side effect
from prompt-biasing** (Δ=0.0000, p=1.07) once the interpreter and
translation are removed from the measurement. Baseline Whisper is already
correct on 95.7% of these specific candidate terms before any injection
at all. This means the large downstream gain this thesis reports elsewhere
is not well explained by injection correcting ASR transcription errors on
these terms — there is very little error left on this population for it
to correct. Whatever produces the downstream improvement is most
plausibly happening further along the cascade: in NLLB's lexical choice
under prompt-conditioned context, or in how consistently the resulting
English phrasing happens to match the interpreter's own wording. This
experiment does not test that mechanism directly — it only rules out "ASR
error correction on these terms" as the primary explanation, which is
itself a genuine, previously untested claim.

## What this does and does not mean for the thesis

It does not undermine the ranking or dynamic-injection stages as
downstream-quality interventions — those remain measured, positive
contributions on their own terms (exp03, exp04, exp04c), and this
experiment does not re-litigate those numbers. It is a different question,
answered for the first time: **whether the mechanism operates by fixing
transcription, and for the thesis's specific discovered term populations,
the evidence says mostly not.** The one condition where injection had
genuine room to help (TF-IDF's lower-accuracy candidate population) is
exactly the one Ch.7 §7.4.3 already identified as the worst-performing
input for downstream quality — a real, unresolved tension worth stating
plainly in Ch.9 rather than picking a side: the terms push can actually
fix on the ASR side are not the same terms that make the pipeline better
downstream.

## Reproducibility

`experiments/exp12_asr_side_push_check/run.py` (generalized to accept
`--glossary`, covers all 9), `run_queue.sh` (sequential per-GPU runner).
Results: `experiments/exp12_asr_side_push_check/results/asr_side_push_check_<glossary>_*.json`
(per-session detail, grounded/ungrounded split) and
`summary_all_glossaries.json` (the table above). Run 2026-08-27
~18:09–20:54, sharded/queued across both GPUs, no crashes, checkpointed
throughout. Significance via the same paired-bootstrap convention as the
rest of Ch.7 (`methods/eval/significance.py`-equivalent, reimplemented
here directly on session-level hit/total pairs since this metric has no
existing dedicated significance helper in `methods/eval/`).
