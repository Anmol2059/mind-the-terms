# exp05 — First-Occurrence vs. Repeat-Occurrence Analysis (Ch.7 §7.5)

See `docs/architecture.md` for thesis-level context. Directly addresses
SUGD's cold-start limitation (thesis Ch.5 §5.2.3): SUGD needs a term to
have already been decoded once (with elevated uncertainty) before it can
flag it, so it cannot catch a term's very first occurrence in a session.

## What it tests

Every domain term in the eval subset is labeled first-occurrence or
repeat-occurrence within its session. TermAcc is reported separately per
group, comparing fused discovery against SUGD alone, to measure how much
of SUGD's contribution depends on prior occurrence, and whether fusion
with TF-IDF and LLM-based proposal recovers first-occurrence terms SUGD
alone would miss.

## Conditions

| Term occurrence | SUGD alone, TermAcc | Fused discovery, TermAcc |
| --- | --- | --- |
| First occurrence in session | TBD | TBD |
| Repeat occurrence in session | TBD | TBD |

## Method notes

Labeling (first vs. repeat occurrence per term per session) is a
preprocessing step against `data/eval_subset/`, not a per-run computation —
should be a versioned artifact under `data/eval_subset/occurrence_labels.*`
once produced, same reasoning as the ES→EN pair identification in
`scripts/preprocessing/`.

## Blocked on

`experiments/exp02_discovery_fusion` (needs the fused discovery pipeline
finalized to compare against).

## Status: Not started
