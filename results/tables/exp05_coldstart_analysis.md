# exp05 — First-Occurrence vs. Repeat-Occurrence TermAcc (thesis Ch.7 §7.5)

Tests SUGD's documented cold-start limitation (Ch.5 §5.2.3) directly:
"SUGD... does not solve the problem of a term that is spoken exactly
once and never again." Since SUGD in this thesis scores each session as
a single non-causal pass (Ch.5's own clarification — within-session
history is available in full by construction, no separate memory
mechanism needed for this offline evaluation), the cold-start signal
here is not "missed a term's chronological first mention" — it's "a
term this thesis's discovery methods only ever get one occurrence-shot
at, versus one they get several."

## Operational definitions

- **First occurrence (singleton)**: a domain term occurring exactly
  once in a session's reference transcript — the worst case for the
  cold-start limitation, no repeat chance available.
- **Repeat occurrence (recurring)**: a domain term occurring 2+ times —
  at least one occurrence beyond the first.

TermAcc is occurrence-counted (Ch.3 §3.3.3): a recurring term's bucket
credits every occurrence in the denominator, not just occurrences after
the first. Each condition scored against its own discovered glossary
(matching every other TermAcc number in this repo).

## Result

| Term occurrence | SUGD alone, TermAcc | Fused discovery, TermAcc |
| --- | --- | --- |
| First occurrence (singleton) | 0.8113 (301/371) | 0.7715 (368/477) |
| Repeat occurrence (recurring) | **0.8646** (1073/1241) | **0.8266** (1706/2064) |

(N = number of distinct term-occurrences-in-session, not distinct term
types — the same term type can contribute to both buckets across
different sessions if it occurs once in one session and multiple times
in another. SUGD alone discovers fewer, more targeted terms overall
(602 total occurrences) than fused (2541 total occurrences), consistent
with SUGD's ~9.8 candidates/session vs. fused's ~17-30/session.)

## Reading this result

**The cold-start limitation is real and directly measurable.** Both
conditions score meaningfully worse on singleton terms than recurring
terms — SUGD alone: 0.8113 vs. 0.8646 (5.3-point gap); fused: 0.7715 vs.
0.8266 (5.5-point gap). This confirms Ch.5 §5.2.3's prediction with real
numbers: a term spoken exactly once and never again is genuinely harder
for this thesis's discovery methods to catch.

**Fusion does not close this gap.** This is the scenario fusion's
argument (Ch.5 §5.1) was specifically supposed to help with — LLM-based
proposal can anticipate a term from context before it's ever spoken,
exactly the case neither SUGD nor TF-IDF (which shares SUGD's
within-session-recurrence dependency) can handle. If fusion's inclusion
of LLM-proposal were rescuing singleton terms, fused's singleton/recurring
gap should be narrower than SUGD alone's, or fused's singleton TermAcc
should exceed SUGD alone's. Neither holds: the gap is essentially the
same size for both conditions (5.5 vs. 5.3 points), and fused's absolute
TermAcc is *lower than SUGD alone's on both buckets*.

This is a second, independent piece of evidence — alongside
`exp04b_fusion_vs_sugd_under_dynamic_policy.md`'s direct comparison
under the full ranking+dynamic-injection pipeline — that fusion is not
currently earning its complexity in this thesis's architecture. Even in
the one scenario fusion was specifically designed to help with, it
doesn't measurably help.

## Reproducibility

`experiments/exp05_coldstart_analysis/run.py` — required zero new GPU
inference. Reuses exp02's already-scored SUGD-alone and fused results
(post-SUGD-truncation-fix rescore, `sugd_2026-08-23_18-39-31.json` /
`fused_2026-08-23_18-39-31.json`), which already saved each session's
translation output and English glossary. Recomputes the per-term
(hits, total) occurrence-count breakdown that `methods/eval/term_acc.py`'s
underlying implementation (`scripts/common/metrics.term_acc`) already
computes internally via `TermAccResult.per_term`, but which the original
exp02 scoring run didn't persist to its output JSON. Run 2026-08-24.
