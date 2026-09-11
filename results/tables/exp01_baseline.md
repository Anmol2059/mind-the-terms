# exp01 — Baseline results

No glossary adaptation applied. 126-pair, 6.11-hour EPIC v2.0 Spanish→English
evaluation subset (see `docs/dataset.md`). **Both arms now fully reproduced
end-to-end in this repo** (`methods/cascade/`, `methods/seamlessm4t/`,
`experiments/exp01_baseline/run.py`).

| Metric | Cascade — thesis-reported | Cascade — **reproduced** | SeamlessM4T v2 — thesis-reported | SeamlessM4T v2 — **reproduced** |
| --- | --- | --- | --- | --- |
| BLEU | 1.48 | **16.67** | 5.90 | **12.01** |
| chrF | 18.50 | **59.24** | 32.12 | **45.38** |
| COMET-DA | 0.567 | **0.715** | 0.614 | **0.665** |
| COMET-Kiwi | 0.521 | **0.531** | 0.503 | **0.481** |
| TermAcc | 0.020 | not yet computable (no glossary — needs exp02) | 0.030 | not yet computable |
| Composite | 0.361 | not computed (formula TBD) | 0.381 | not computed |

Runs: `experiments/exp01_baseline/results/summary_cascade_2026-08-23_09-20-39.json`,
`experiments/exp01_baseline/results/summary_seamless_2026-08-23_11-26-30.json`
(per-utterance detail alongside each). Logs in
`results/logs/exp01_baseline/{cascade,seamless}_<timestamp>/run.log`.

## Headline change: cascade now leads on every reproduced metric

The thesis-reported baseline has SeamlessM4T v2 ahead of the cascade on
BLEU, chrF, COMET-DA, and COMET-Kiwi (cascade only wins on nothing in that
table). The reproduction here **reverses that on every metric**: cascade
now leads SeamlessM4T v2 across the board. This is a substantive change to
the baseline story in thesis Ch.1/Ch.4, not just a magnitude shift, and
should be reviewed before being taken as final.

## Why the numbers moved: two real bugs found and fixed during reproduction

**Cascade arm** — `methods/cascade/nllb_mt.py`: NLLB-200-3.3B's default
beam search silently drops later sentences of multi-sentence input (no
error, confirmed on real EPIC utterances — e.g. a two-sentence utterance
where "Mr Rubic has the floor" was dropped entirely). Fixed by translating
sentence-by-sentence. Diagnostic evidence: COMET-Kiwi (the one metric that
never touches the reference) barely moved (0.531 vs. reported 0.521),
while every reference-based metric (BLEU, chrF, COMET-DA) jumped
substantially — consistent with the original hypotheses having been
systematically shorter than they should be.

**SeamlessM4T arm** — `methods/seamlessm4t/seamless_m4t.py`: the speech
encoder's relative position embedding has quadratic-looking memory scaling
with audio length. 253 seconds of audio processed fine; 375 seconds
triggered a CUDA OOM trying to allocate 42 GiB for one utterance (on a
48 GB GPU). EPIC speeches run up to ~700+ seconds, so long-form audio has
to be chunked before reaching the model — fixed by splitting into 30-second
windows and concatenating translations. Whether/how the originally
reported SeamlessM4T numbers handled this is unknown from the repo alone;
it's plausible the original run either chunked differently or silently
failed/skipped long utterances, which would also explain a discrepancy in
this direction.

For the SeamlessM4T arm, unlike the cascade arm, COMET-Kiwi is not a clean
diagnostic signal — it also moved (0.481 vs. reported 0.503, i.e. lower,
not matching), so the "one clean bug, one clean signature" story from the
cascade arm doesn't carry over as cleanly here. Treat the SeamlessM4T
reproduction as a real, working end-to-end run, but with less certainty
about exactly why it differs from the reported figures.

## Normalization's contribution (separate from the bugs above)

Normalizing EPIC's transcription-convention markers
(`methods/eval/normalization.py`) before scoring raises cascade BLEU
further (9.83 unnormalized -> 16.67 normalized on the same hypotheses),
consistent with Ch.3 §3.1.3's own reasoning for why normalization is
necessary. This part of the gap is expected, not a discrepancy.
