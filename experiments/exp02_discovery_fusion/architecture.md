# exp02 — Discovery Fusion Contribution (Ch.7 §7.2)

See `docs/architecture.md` for thesis-level context.

## What it tests

Whether fusing three discovery methods (SUGD, TF-IDF, LLM-based proposal —
`methods/discovery/`) earns its added complexity over any single method
used alone, holding ranking and injection fixed at their best-performing
configuration (once exp03/exp04 establish that). Specifically tests whether
fusion recovers terms SUGD's cold-start limitation would otherwise miss
(see `experiments/exp05_coldstart_analysis`).

## Inputs

- Same eval subset as exp01.
- `methods/discovery/sugd/`, `methods/discovery/tfidf/`,
  `methods/discovery/llm_proposal/`, `methods/discovery/fusion.py`.
- Fixed ranking + injection config (best config from exp03/exp04).

## Conditions

| Discovery condition | Candidate recall | TermAcc | Composite |
| --- | --- | --- | --- |
| SUGD alone | TBD | TBD | TBD |
| TF-IDF alone | TBD | TBD | TBD |
| LLM-based proposal alone | TBD | TBD | TBD |
| Fused (all three) | TBD | TBD | TBD |

## Blocked on

Rank fusion method not yet finalized (thesis Ch.5 §5.5 — reciprocal rank
fusion vs. a weighted combination of the three methods' scores; author
decision, not something to guess at here).

## Status: Not started
