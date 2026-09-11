# exp20 — SUGD-lite: an evidence-driven simplification of this thesis's own discovery method, and what the ablation revealed

Not a new method. A targeted attempt to improve SUGD using two findings
from exp18/exp19, plus an ablation that **partly refuted the premise** and
uncovered a previously undocumented role for one of SUGD's components.

## The two findings this was built on

1. **exp18** (word-level error detection, 126 sessions, 21,848 words):
   `decoder_entropy` detects genuine ASR errors at **AUC 0.918**
   [0.894, 0.938], while `sample_disagreement` reaches only **0.798** —
   and combining them does **not** beat entropy alone (0.910 vs 0.918).
   SUGD computes both. The disagreement half costs **5 extra sampled
   decodes per 30-second chunk**.

2. **exp19** (glossary quality audit): SUGD proposes function words and
   non-terminology as "domain terms" **18.5%** of the time, the worst rate
   of any discovery method in this thesis (LLM-based methods: 0.5–2.6%).

**The hypothesis**: drop the 5-sample disagreement pass entirely (≈5×
cheaper discovery), add an explicit function-word filter, and get cleaner
candidates at no loss.

## Result: the filtered variant is substantially cleaner

Measured over all 126 sessions, against the same EPIC gold transcripts:

| Glossary | terms | **grounded** (appears in real transcript) | **junk-term rate** |
| --- | --- | --- | --- |
| `sugd` (original) | 2,474 | 80.0% | 13.5% |
| **`sugd_lite`** (entropy-only + filter) | 3,526 | **91.6%** | **0.7%** |
| `sugd_lite_nofilter` (entropy-only, no filter) | 3,709 | 90.5% | **46.2%** |
| `gemini_proposal` (reference) | 1,238 | 100.0% | 0.6% |
| `tfidf` (reference) | 2,520 | 98.8% | 2.1% |

`sugd_lite` improves on SUGD on **both** axes — grounding 80.0% → 91.6%,
junk 13.5% → 0.7% — while costing roughly **one fifth** of the compute
(one greedy decode instead of one greedy plus five sampled decodes per
chunk). Its junk rate now matches the frontier-LLM proposal method (0.6%).

## The ablation refuted half the hypothesis — and explained why

`sugd_lite_nofilter` (entropy-only ranking, **no** filter) has a **46.2%
junk rate — far worse than the original SUGD's 13.5%.** Dropping
disagreement without adding filtering makes candidate quality *much*
worse, not neutral.

**Why**: `sample_disagreement` has been doing a second, undocumented job.
Measured directly across all 45,371 words:

| Signal | mean on function/short words | mean on content words | content : function ratio |
| --- | --- | --- | --- |
| `decoder_entropy` | 0.1148 | 0.0922 | **0.80×** (backwards) |
| `sample_disagreement` | 0.0904 | 0.1219 | **1.35×** |

**`sample_disagreement` scores content words 1.35× higher than function
words; `decoder_entropy` scores them 0.80× — i.e. it ranks function words
*higher*.** So although exp18 showed disagreement is the weaker *error
detector*, inside SUGD it has been acting as a de-facto **content-word
filter**, suppressing exactly the function words that entropy alone
promotes.

This is a genuine, previously undocumented property of SUGD's design, and
it corrects the naive reading of exp18. The right conclusion is **not**
"drop the sampling pass because entropy detects errors better" — it is
"the sampling pass earns its keep through filtering, not detection, and an
explicit lexical filter can replace it at ~1/5 the compute."

## Two bugs found and fixed while building this

1. **Accent stripping (mine, caught before any scoring).** The first
   version keyed candidates on their accent-normalized form and stored
   *that*, emitting `senor`/`ejercito` instead of `señor`/`ejército` —
   reproducing precisely the ungrounded-term defect exp13 diagnosed
   (injecting a string that never appears in the real transcript). Fixed
   to de-duplicate on the normalized key while storing the original
   surface form.

2. The filter drops **52.4%** of word tokens as function words, short
   tokens, or digits — a large fraction, stated explicitly because it
   means `sugd_lite` is a substantially more aggressive filter than
   anything else in this thesis, and that aggressiveness is a design
   choice a reviewer may want justified rather than assumed.

## Status: candidate quality validated, downstream effect NOT yet measured

Everything above measures **candidate quality** (grounding, junk rate) —
intrinsic properties, no ASR decoding required. **Whether `sugd_lite`
actually performs better downstream (ASR-side push check per exp12, or the
full ranking+dynamic pipeline per exp04c) has not been run.** Cleaner
candidates are a necessary but not sufficient condition for better
end-to-end results, and this thesis has repeatedly found that intrinsic
improvements do not automatically transfer (exp07's RAGM, exp09's
round-trip fusion, exp11's graph-MoE all failed at exactly that step).

**The claim that is currently supported**: on `whisper-large-v3`, SUGD's
candidate quality can be improved and its cost cut ~5× by replacing the
sampling pass with an explicit lexical filter. **The claims that are NOT
supported**: (a) that this improves TermAcc or COMET-Kiwi — unrun; (b)
that it holds for other ASR models — **exp21 shows it does not**. On
`whisper-small`, `sample_disagreement` is the *strongest* error detector
(AUC 0.904 vs `decoder_entropy`'s 0.741), so dropping the sampling pass
would be actively harmful exactly in the weak-ASR regime this thesis
targets. **SUGD-lite should be considered a large-model optimization
only.** See `results/tables/exp21_cross_model_generalization.md`.

## Reproducibility

`experiments/exp20_sugd_lite/make_glossary.py` (CPU only, reuses exp18's
per-word `decoder_entropy` for all 126 sessions; `--no-filter` reproduces
the ablation). Outputs `data/glossaries/discovered/sugd_lite/` and
`sugd_lite_nofilter/`, both in the standard `{"word", "score"}` candidate
format so they drop into `score_dynamic.py` / exp12's checker by
registering the name.
