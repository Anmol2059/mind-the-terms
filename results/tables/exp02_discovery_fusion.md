# exp02 — Discovery Fusion Contribution (thesis Ch.7 §7.2)

> **Superseded metric — read with exp22.** Every TermAcc figure below is the
> pre-correction, *ungrounded* number. exp22 showed this population is inflated
> by candidates that never appear in the gold Spanish transcript: an
> already-English candidate survives es→en translation unchanged and then
> matches the English reference too easily. The corrected, grounded-only
> figures:
> - 0.8524 → **0.8277** (sugd alone)
>
> The correction **reorders the results table**, so
> comparisons made in this write-up may no longer hold. See
> `results/tables/exp22_grounded_rescore.md`. Kept as written for audit; the
> conclusions here are the ones drawn at the time, not the current ones.

**Updated 2026-08-23 ~20:10** with corrected `sugd`/`fused` numbers after
fixing a 30-second audio-truncation bug in `methods/discovery/sugd/sugd.py`
(see below) — this superseded the original version of this table. `tfidf`
and `llm_proposal` conditions are unaffected (they operate on text, never
touch audio directly) and are unchanged from the original run.

Real result, all 126 sessions. Injection held fixed at prompt-based
biasing (uniform, no confidence gating). TermAcc uses each condition's
own discovered glossary as the term list. Significance is a paired
bootstrap ($n=10{,}000$) on per-utterance COMET-Kiwi against the exp01
baseline.

| Discovery condition | Candidates/session (avg) | TermAcc | COMET-Kiwi | Δ vs. baseline | p-value |
| --- | --- | --- | --- | --- | --- |
| **SUGD alone** | ~12.8 | **0.8524** (1374/1612) | **0.5252** | -0.0062 | **0.253 (n.s.)** |
| TF-IDF alone | ~12.5 | 0.8047 (1269/1577) | 0.5230 | -0.0085 | 0.084 (n.s.) |
| LLM-based proposal alone | ~3.2 | 0.8383 (337/402) | 0.5309 | -0.0006 | 0.896 (n.s.) |
| **Fused (all three, this thesis)** | ~20.2 | **0.8162** (2074/2541) | **0.5183** | -0.0132 | **0.053 (borderline n.s.)** |

(Baseline for reference, exp01: COMET-Kiwi 0.531, no injection.)

## Why these numbers changed from the original run

`methods/discovery/sugd/sugd.py` (like several other modules found during
this session — SeamlessM4T, logit_biasing.py, the LoRA fine-tuning
comparison) called `transformers.WhisperForConditionalGeneration.generate()`
directly on raw audio, which silently truncates to the first 30 seconds
of any longer clip — no error, no warning. **84% of the 126 eval-subset
sessions run past 30 seconds** (median 136.5s, up to 1512s), so the
original SUGD discovery pass only ever analyzed a small fraction of most
sessions' audio. Fixed by chunking into 30-second windows, decoding each
independently, and concatenating word-level entropy/disagreement scores
before the final normalization. SUGD (and, downstream, the fused
glossary that incorporates it) was rerun for all 126 sessions against the
corrected code, then this scoring pass was rerun against the corrected
glossaries.

The corrected SUGD candidates are more complete (1612 term occurrences
found vs. 1234 before, ~12.8 candidates/session vs. ~9.8) and, it turns
out, more accurate when injected: TermAcc improved from 0.806 to 0.852,
and the translation-quality cost that was previously statistically
significant ($p{<}0.001$) is no longer distinguishable from noise
($p=0.253$). The same pattern carries through to the fused condition
(which incorporates SUGD's output): TermAcc improved from 0.790 to
0.816, and the quality cost moved from clearly significant ($p=0.012$)
to borderline ($p=0.053$, just above the conventional 0.05 threshold).

## Revised interpretation

The original headline — "fusion performs worse than every individual
method, with a statistically significant cost" — **no longer holds
cleanly**. Fused's COMET-Kiwi cost is now only marginally non-significant
rather than clearly significant, and its TermAcc gap relative to the
best individual method (LLM-proposal alone, 0.838) has narrowed from 4.9
points to 2.2 points. Fused is still not the best-performing condition on
either metric — SUGD alone now has both the highest TermAcc and the
smallest, most clearly non-significant cost of any condition, individual
or fused — but "fusion actively hurts" is a materially overstated
characterization of the corrected data. The candidate-volume/prompt-
crowding explanation from the original write-up (fused injects far more
candidates per session than any individual method, competing for
Whisper's 224-token prompt budget) likely still applies as a partial
explanation for why fused doesn't outperform SUGD alone specifically, but
the effect is smaller now that SUGD's own candidate quality has improved.

## Reproducibility

`experiments/exp02_discovery_fusion/score.py --conditions sugd,fused`,
rerun 2026-08-23 ~18:39–20:04 (only these 2 of 4 conditions needed
rescoring; `tfidf`/`llm_proposal` results from the original 13:30 run
remain valid). Per-utterance detail and full JSON summaries in
`experiments/exp02_discovery_fusion/results/` (files timestamped
`2026-08-23_18-39-31` for the corrected `sugd`/`fused` results).
