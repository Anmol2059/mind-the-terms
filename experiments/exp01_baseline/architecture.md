# exp01 — Baseline (Ch.7 §7.1)

See `docs/architecture.md` for thesis-level context.

## What it tests

Cascade (Whisper large-v3 → NLLB-200-3.3B) vs. SeamlessM4T v2, no glossary
adaptation of any kind applied to either system, on the 130-speech, 6.3-hour
EPIC v2.0 ES→EN evaluation subset. Establishes the reference point every
other experiment (exp02–exp05) is measured against.

## Inputs

- `data/eval_subset/` — the 130-speech manifest.
- `data/processed/` — 16 kHz mono resampled audio + normalized transcripts.
- `configs/global_config.yaml` for model/decoding defaults.

## Method

- Cascade: Whisper large-v3 (default decoding, no `initial_prompt`, no
  logits processor) → NLLB-200-3.3B, both used as released, no fine-tuning.
- SeamlessM4T v2: same audio, same protocol, default inference config.
- Scored with the full composite protocol (`methods/eval/`): COMET-DA,
  COMET-Kiwi, TermAcc, BLEU, chrF.

## Outputs

- Per-utterance hypotheses under `experiments/exp01_baseline/results/`.
- Aggregated metrics table committed to `results/tables/exp01_baseline.md`.

## Status: Done

| Metric | Cascade (Whisper + NLLB) | SeamlessM4T v2 |
| --- | --- | --- |
| BLEU | 1.48 | 5.90 |
| chrF | 18.50 | 32.12 |
| COMET-DA | 0.567 | 0.614 |
| COMET-Kiwi | 0.521 | 0.503 |
| TermAcc | 0.020 | 0.030 |
| Composite | 0.361 | 0.381 |

The headline finding: both systems sit in a plausible range on BLEU, chrF,
and the two COMET variants, but both fail almost totally on TermAcc. This
is the result every experiment in exp02–exp05 is trying to move.

Composite weighting formula is not yet finalized upstream (thesis Ch.3 §3.3.5,
TODO) — treat the Composite column as provisional until that's fixed.
