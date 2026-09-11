# exp07 — Retrieval-Augmented Glossary Memory (RAGM): a proposed architecture, tested and found not to help on this corpus

Not one of the thesis's originally planned 5 experiments, and not a
follow-up ablation of an existing result — a new architecture proposed
this session, directly grounded in a real, current line of work outside
speech processing: Zancato & Achille's "Train/Test-Time Adaptation with
Retrieval" (CVPR 2023) and its ICCV 2025 successor (test-time
retrieval-augmented adaptation for vision-language models) — training-
free test-time adaptation via a growing memory bank, retrieved by
similarity at inference time. Applied here to the one problem this
thesis has confirmed but never fixed: SUGD's cold-start limitation
(`results/tables/exp05_coldstart_analysis.md` — a term spoken exactly
once has no in-session chance to be flagged, and same-session fusion
does not rescue it).

## The idea

EPIC v2.0's 126 sessions cluster into 23 parliamentary events; 19 of
those events (122/126 sessions, 97% coverage) have 2+ sessions on the
same debate topic. A term that is a singleton *within* one session is
frequently not a singleton *across* the sessions of its event. RAGM
pools each session's SUGD+LLM-proposal glossary (this session's own
best-performing 2-method fusion) with an RRF-fused "memory" built from
every *other* session in the same event (leave-one-out, the same
technique already used for TF-IDF's background corpus in Chapter 5),
then scores through the existing ranking-plus-dynamic-injection pipeline
(chosen deliberately over prompt-only injection: RAGM's memory pool
nearly always fills the top-30 RRF cap, avg 29.8 candidates/session vs.
SUGD+LLM's ~13-16, which risks the same prompt-crowding problem that
hurt the full 3-method fusion — the ranking stage's job is exactly to
pick the genuine best few from a wide pool like this).

## Result: does not help, on either measure tested

**Aggregate, full 126 sessions, τ=0.01/β=100:**

| Condition | TermAcc | COMET-Kiwi | Δ vs. baseline (p) |
| --- | --- | --- | --- |
| SUGD alone + dynamic | 0.8524 | 0.5230 | −0.0085 (p=0.1124, n.s.) |
| Fused (3-method) + dynamic | 0.8087 | 0.5222 | −0.0093 (p=0.128, n.s.) |
| SUGD+LLM (2-method) + dynamic | 0.8444 | **0.5267 (best)** | −0.0047 (p=0.3436, n.s.) |
| **RAGM + dynamic** | 0.8469 | **0.5196 (worst)** | **−0.0119 (p=0.0190, only significant cost)** |

RAGM's TermAcc (0.8469) is respectable, second only to SUGD alone. But
its COMET-Kiwi is the **lowest of any dynamic-policy configuration
tested in this thesis**, and it is the **only one of the four whose
quality cost against baseline reaches conventional significance**
(p=0.019 — every other condition tested tonight, at any injection
setting, was non-significant). Widening the candidate pool via
cross-session retrieval did not come free.

**The direct test of RAGM's actual purpose — does it close the
singleton-term gap:**

| Condition | Singleton TermAcc | Recurring TermAcc | Gap |
| --- | --- | --- | --- |
| SUGD alone | 0.8113 (301/371) | 0.8646 (1073/1241) | 5.33 pts |
| Fused (3-method) | 0.7715 (368/477) | 0.8266 (1706/2064) | 5.51 pts |
| **RAGM** | 0.7864 (313/398) | 0.8599 (1590/1849) | **7.35 pts** |

RAGM's singleton TermAcc (0.7864) sits between the two existing
conditions — not a floor, not a ceiling. But its singleton/recurring
**gap is larger, not smaller**, than either same-session-only condition.
Cross-session memory did not close the cold-start gap; on this
corpus and this implementation, it made the disparity between
easy-to-catch and hard-to-catch terms worse, not better.

## Reading this result honestly

This is a real negative finding for a well-motivated architecture, not
a failed implementation — the code path is validated (smoke-tested, ran
cleanly across all 126 sessions with the standard checkpoint+retry
infrastructure), and the retrieval mechanism itself works as designed
(122/126 sessions genuinely pooled cross-session terms; the 4
single-session-event sessions correctly fell back to their own
glossary). Two plausible, untested explanations for why it doesn't help:

1. **Topical proximity is not the same as referential proximity.**
   Sessions in the same EPIC event share a debate topic, but a term
   retrieved from another session's discussion of that topic is not
   guaranteed to be a term this specific session's speaker actually
   uses — "Turkey accession" debates recur across sessions, but the
   specific named entities, dates, and procedural terms a given speaker
   invokes vary session to session. Retrieval by event membership is a
   coarse proxy for relevance, coarser than the similarity-based
   retrieval (embedding or nearest-neighbor) the CVPR/ICCV precedent
   this architecture is grounded in actually uses.
2. **A tripled candidate pool dilutes the ranking stage's own value.**
   The ranking stage (Chapter 6, exp03) earns its keep by picking a
   real top-6 from a modest pool; asked to pick 6 good candidates from
   ~30 mostly-irrelevant retrieved terms plus a session's own ~15
   genuine candidates is a harder discrimination problem than picking 6
   from 15-20 to begin with, and the significant quality cost found here
   is consistent with the ranking stage occasionally promoting an
   irrelevant retrieved term into the forceful injection tier.

## What this does and does not mean for the thesis

It does not undermine the ranking or dynamic-injection stages, both
remain solid, positive, well-evidenced contributions on their own terms
(exp03, exp04, exp04c) — it is specific to this particular way of
widening the discovery-stage candidate pool. It also does not mean
cross-session memory for glossary discovery is a dead end in general:
a more precise retrieval signal (semantic similarity of the transcript
so far, rather than coarse event membership; or restricting retrieved
terms to those independently confirmed high-value by the ranking
stage in their originating session, rather than pooling everything a
neighboring session discovered) is a concrete, better-specified next
step this result points toward directly, not a vague "more work needed."
Reported here as a real, informative negative result, following this
whole session's convention: state the honest number, offer a plausible
mechanism, don't spin it.

## Reproducibility

`experiments/exp07_retrieval_memory/make_ragm_glossaries.py` (pure CPU,
writes `data/glossaries/discovered/ragm/*.json`, 126 sessions, 122 used
cross-session memory / 4 fell back to own-glossary-only).
`experiments/exp04_injection_ablation/score_dynamic.py --glossary ragm`
(extended this session, same as `fused_sugd_llm` before it), run
2026-08-25 ~17:20–21:09 sharded across both GPUs, unusually slow
(several hours instead of the typical ~20-30 minutes) due to severe,
unrelated shared-disk contention from another user's job (confirmed via
`iostat`, disk at 100% utilization, 8 concurrent dataloader workers) —
not a property of RAGM's own compute cost. Combined via
`finalize_dynamic.py --glossary ragm --tau 0.01 --beta 100.0 --num-shards 2`.
Cold-start bucketing: `experiments/exp05_coldstart_analysis/run_ragm.py`
(new script, reconstructs each session's translated English glossary —
not persisted in the scored result JSON — and reuses exp05's own
`bucket_condition()` for an apples-to-apples comparison; needed zero
audio re-decode, just NLLB word-translation, a few minutes total).
