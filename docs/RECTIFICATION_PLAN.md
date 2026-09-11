# Rectification plan — comparisons that will not survive a committee

Written 2026-08-31 after exp28's first run. Everything here is a
**measurement/comparison defect**, not a bug in the models or the pipeline.
None of it requires re-decoding: the system outputs are already cached, so
almost all of this is CPU work on `experiments/exp01_baseline/results/` and
`experiments/exp04_injection_ablation/results/`.

Ordered by how badly it damages the thesis if a reviewer finds it first.

---

## P0 — The headline "0.020 → 0.85" is not a valid before/after

**The defect.** The two numbers are scored on different term lists. `0.020`
comes from an oracle list whose construction is undocumented and predates
this repository (Ch.3 already carries a TODO admitting this). `0.85` comes
from each condition's *own discovered glossary*. Switching from a hard,
independent list to the system's own proposed list accounts for most of the
83-point gap before adaptation does anything at all.

**Status: MEASURED, and the honest number is worse than the headline.**
exp28 Part A scores the unadapted baseline and the adapted output against the
*same* grounded top-6 glossary, per condition, with a session-clustered
paired bootstrap:

| condition | baseline | adapted | delta | 95% CI | p |
| --- | --- | --- | --- | --- | --- |
| sugd alone | 0.8442 | 0.8312 | −0.0130 | [−0.0358, +0.0087] | 0.285 |
| fused (3-method) | 0.8884 | 0.8641 | **−0.0243** | [−0.0489, −0.0039] | **0.023** |
| fused_sugd_llm | 0.8320 | 0.8280 | −0.0040 | [−0.0231, +0.0173] | 0.750 |
| fused_sugd_gemini | 0.8369 | 0.8273 | −0.0096 | [−0.0341, +0.0165] | 0.490 |
| fused_sugd_claude | 0.8482 | 0.8381 | −0.0101 | [−0.0339, +0.0125] | 0.439 |
| ragm | 0.8561 | 0.8469 | −0.0092 | [−0.0236, +0.0054] | 0.271 |
| fused_sugd_llm_roundtrip | 0.7793 | 0.7793 | +0.0000 | [−0.0331, +0.0345] | 1.000 |

**Not one condition improves.** Six of seven trend negative, one is exactly
zero, and the only statistically significant result is a condition getting
*worse*. This systematises what exp11 saw once (baseline 0.8563 vs injected
0.8444) and exp12 explained mechanistically (the ASR is already 92–99%
correct on these terms, so there is nothing for injection to recover).

**What to do.**
1. Stop reporting `0.020 → 0.85` as a before/after. It is a term-list swap.
2. Report the table above as the honest effect of the adaptation pipeline on
   terminology recall.
3. Finish exp28 Part C (below) to get a legitimate independent-list number.
4. Rewrite the Ch.1/Ch.7/Ch.10 framing around what the pipeline actually
   does: it produces a *usable session glossary* and it does so training-free
   — the terminology-recall gain that was claimed for it is not there.

---

## P1 — Cross-condition comparisons are also on different term lists

**The defect.** exp02 and exp04b conclude "SUGD alone beats the 3-method
fusion", but every condition is scored on its *own* glossary. exp28 Part A
shows the unadapted baseline alone varies from **0.7793 to 0.8884** across
those glossaries — an 11-point spread with no system difference whatsoever.
The conditions are being compared at different difficulty levels.

This directly threatens the chapter's most-repeated negative finding
("fusion does not earn its complexity"), which may be partly or wholly an
artifact of fusion proposing more and harder terms.

**What to do.** exp28 Part B: score every condition's cached output against
one common term list (the independent oracle from Part C is the right
choice), so the only thing varying is the system. **Until that runs, no
cross-condition TermAcc ranking in Ch.7 is safe**, including the corrected
exp22 table currently presented as the headline result.

**Caveat found while building Part A:** the `fused` glossary has only 59%
translation-cache coverage against 100% for the others, so its Part A row
drops ~41% of its terms. The within-condition delta is still valid (both
sides use the identical list) but its *level* is not comparable to the other
rows. Part B must translate the missing terms first.

---

## P2 — The independent oracle glossary (the replacement for 0.020)

**Status: built, blocked on translation, running now.**
`experiments/exp28_fair_comparison/run.py::build_independent_oracle`
constructs a term list from the gold Spanish transcript alone — tokens of
≥5 characters, alphabetic, not in a parliamentary-register stoplist, with
corpus document frequency ≤ 5%, ranked by rarity. **No discovery method's
output is consulted at any point**, so it is independent of everything being
evaluated. 738 terms, 5.9 per session. Sample:

```
Gebhardt, proseguir, Oostlander, Turquía, adhesión
minorías, ausentarse, Copenhague, ejército
Napoletano, minidebate, agradeciéndole
```

These are recognisably domain terms — proper names, institutional and
procedural vocabulary — which is what the oracle list was always supposed to
contain.

**This must be labelled a NEW construction, not a recovery of the original
0.020 list.** Presenting a rebuild as reproducing the original would
overstate a continuity that does not exist.

**Status: COMPLETE.** Translation finished (588 terms, cache now 3,225).
Scored against the independent list, the unadapted baseline reaches
**0.7828** — not 0.020 — and **every adapted condition is significantly
worse** (−0.030 to −0.045, p from 0.0002 to 0.11). Full table in
`results/tables/exp28_fair_comparison.md`.

The list was checked for exp22's inflation mechanism and is clean: 3.1% of
terms translate to an identical string (vs 48.3% ungrounded in the former
headline glossary), and proper-noun-like terms score 0.50, *below* common
words at 0.81.

---

## P3 — Other comparisons with the same or related defect

| # | Where | Defect | Cost to fix |
| --- | --- | --- | --- |
| 1 | **exp05 cold-start** | Compares SUGD (602 term-occurrences) against fused (2541) on their own separate glossaries, then attributes the difference to cold-start behaviour. Same confound as P1. | CPU, ~20 min, reuse exp28 machinery |
| 2 | **exp03 ranking table** | The COMET-Kiwi-delta row is computed on 60 sessions; the other two rows on all 126. They are presented as adjacent rows of one table. | GPU, ~2 h, to extend to 126 |
| 3 | **exp17 whisper-small** | The −11.7pp injection-harm finding is on an n=20 subsample, not 126, and is cited in Ch.7 next to full-corpus numbers. | GPU, ~1 h |
| 4 | **exp15 Claude vs Gemini** | Claude's proposals were produced manually from truncated transcripts; Gemini's were scripted over full ones. The two are compared directly as "discovery LLMs". Already stated in the text, but the comparison is still tabulated as if controlled. | Blocked: needs an Anthropic API key |
| 5 | **Composite score** | The published values (0.361 / 0.381) cannot be reproduced by any stated formula; a scale-normalised equal-weight mean gives 0.262 / 0.305. The formula is unknown. | Author decision: define it, or drop the composite entirely |
| 6 | **Baseline TermAcc / Composite cells** | Still `TBD` in Table 7.1 — the thesis's own motivating table has empty cells. | Resolved by P2 |
| 7 | **Translation-cache quality** | Spot check shows junk entries (`'167' → 'other'`, `'100' → '100 and'`). Numeric tokens should never have been glossary candidates; check whether any reached a scored top-6. | CPU, ~30 min |

### Already fixed by earlier sessions — no action needed
- **exp14 semantic TermAcc** now carries a correction banner with the honest
  grounded denominators (1190 / 1622 rather than 1934 / 2234).
- **exp22** grounded re-score is applied throughout Ch.7.
- **exp19** BH-FDR correction across all 39 tests is applied and the four
  lost findings are softened in the text.

---

## Execution order

1. ~~exp28 Part A~~ **done** — the honest before/after table above.
2. ~~exp28 Part C~~ **done** — baseline 0.7828 on the independent list; every
   adapted condition significantly worse.
3. **exp28 Part B** — re-rank all conditions on that one common list; decide
   whether "fusion does not earn its complexity" survives.
4. **Rewrite** Ch.1 §1.1, Ch.7 §7.1, Ch.9 §9.1, Ch.10 around the corrected
   numbers. This is the largest piece of work and it is writing, not compute.
5. P3 items 1 and 7 (CPU). Then 2 and 3 if GPU frees up.
6. Author decisions: P3 items 4 and 5.

## What this does *not* touch

The error-detection track (exp18/21/25/26) is scored against gold
per-word labels, not against discovered glossaries, so it does not share this
defect. exp21's scale-inversion finding and exp26's detection result stand as
reported. exp23's oracle ceiling also stands — it is explicitly a ceiling
built from gold labels and was never presented as deployable.
