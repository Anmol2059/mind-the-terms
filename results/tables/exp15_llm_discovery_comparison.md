# exp15 — Does discovery quality scale with LLM capability? Gemini and Claude as term-proposal methods

Not one of the thesis's originally planned experiments. `llm_proposal`
(Ch.5, throughout Ch.7) uses Qwen2.5-1.5B-Instruct — a small, local model
— to propose candidate domain terms. This experiment asks the natural
follow-up: does discovery quality change with a substantially more
capable LLM doing the same proposal task? Two new discovery methods were
built and fully scored through the identical pipeline (RRF fusion with
SUGD, real per-term COMET-Kiwi ranking, tau=0.01/beta=100 dynamic
injection — same as every other dynamic-policy condition in Ch.7):

- **`gemini_proposal`** — Gemini 3.6 Flash, same prompt task as
  `llm_proposal`, scripted (`methods/discovery/gemini_proposal/`), with a
  grounding-and-repair step applied at generation time (despace
  underscore-joined candidates, back-translate ungrounded candidates via
  NLLB, drop what still doesn't ground) rather than retrofitted after the
  fact.
- **`claude_proposal`** — the same task performed manually, by direct
  reading of each session's transcript (not scripted — no Anthropic API
  key was available in this environment; this is a real methodological
  difference from `gemini_proposal`, stated plainly, not hidden). Worked
  from 80-word transcript snippets rather than full transcripts, for
  tractability across 126 sessions in one sitting; several proposals
  extrapolated from session topic rather than verified text and were
  correctly caught and dropped by the same grounding check used
  everywhere else this session (7/213, 3.3% ungrounded — see "Candidate
  volume" below for why this rate is so much lower than the other two
  methods).

## Candidate volume, a real difference between the three methods

| Method | Avg. grounded candidates/session |
| --- | --- |
| Gemini 3.6 Flash | 9.8 |
| Qwen2.5-1.5B (`llm_proposal`, existing) | 5.6 |
| Claude (manual) | 1.6 |

Gemini proposes substantially more candidates per session than either
alternative. Combined with SUGD's own candidate list under RRF fusion,
this produced a large average prompt-tier count (25.6 terms/session for
`fused_sugd_gemini`, vs. 19.0 for `fused_sugd_claude`) — the same
prompt-crowding risk exp02 originally diagnosed in the full 3-method
fusion. That this did not visibly hurt `fused_sugd_gemini`'s result here
is itself informative, addressed below.

## Result

| Condition | Discovery method | TermAcc | COMET-Kiwi | BLEU | chrF | Δ vs. baseline (p) | avg prompt/logit tier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **fused_sugd_gemini** | Gemini 3.6 Flash | **0.8635 (2234 terms)** | 0.5230 | 16.41 | 58.67 | −0.0085 (p=0.1436, n.s.) | 25.6 / 0.8 |
| fused_sugd_llm (thesis headline, Ch.7 §7.4.4) | Qwen2.5-1.5B | 0.8444 | **0.5267 (best of all conditions)** | 16.27 | 58.38 | −0.0047 (**p=0.3436, safest of all conditions**) | — |
| fused_sugd_claude | Claude (manual) | 0.8465 (1752 terms) | 0.5228 | 16.46 | 58.82 | −0.0087 (p=0.1178, n.s.) | 19.0 / 0.8 |
| SUGD alone + dynamic (for reference) | — | 0.8524 | 0.5230 | 16.66 | 58.94 | −0.0085 (p=0.1124, n.s.) | — |

`fused_sugd_gemini`'s TermAcc (0.8635) is **the highest of any
dynamic-policy configuration tested anywhere in this thesis**, beating
the previous best (SUGD alone, 0.8524) by more than a full point. It does
**not** win on COMET-Kiwi or on quality-cost significance — `fused_sugd_llm`
keeps both of those. This is reported as a genuine trade-off, following
this session's consistent convention, not smoothed into a single winner.

## Reading this honestly

**Why Gemini's high candidate volume didn't visibly cost it, unlike the
original 3-method fusion's prompt-crowding failure**: candidate volume
alone is not sufficient to reproduce that failure mode — the original
diagnosis (Ch.7 §7.4.3) was specifically about *low-value* terms (TF-IDF's
corpus-frequent-but-not-necessarily-important candidates) consuming
prompt budget. Gemini's larger candidate count appears to be substantially
higher-*quality* volume (every candidate is grounding-checked, and the
prompt is explicitly instructed toward "domain-specific, technical, or
institutional terms," not literal transcript n-grams the way TF-IDF is
built). This is a plausible, not directly tested, explanation for why more
candidates helped here rather than hurt — worth a controlled follow-up
(same candidate count, varying quality) before stating as fact.

**Claude's result, despite an order-of-magnitude fewer candidates than
Gemini's, lands close to the existing thesis headline (0.8465 vs.
0.8444)** — consistent with (not proof of) a "quality over quantity" story
for LLM-based discovery, but confounded by the real methodological
difference noted above (manual proposal from truncated 80-word snippets,
vs. Gemini's scripted pipeline against full transcripts) — a controlled
comparison (same model, same context window, same automation) would be
needed to separate "fewer, better-targeted terms" from "less information
per session" as the actual explanation.

## What this means for the thesis

A genuine, reportable improvement on TermAcc specifically, from swapping
the discovery-stage LLM — worth a place in Ch.7's table alongside the
existing conditions, with the same trade-off framing used throughout this
thesis (no single condition wins on every metric). Not yet recommended as
a replacement for the thesis's stated headline configuration without
author review, since `fused_sugd_llm`'s COMET-Kiwi/significance advantage
is real and may matter more for the thesis's actual argument than a
TermAcc gain, depending on how Ch.9 chooses to weight the two.

## Reproducibility

`methods/discovery/gemini_proposal/gemini_proposal.py` (scripted, ~7s/session,
`gemini-3.6-flash` via `google-genai`), `experiments/exp15_claude_proposal/`
(manual proposals, `batch1_terms.json` + `batch2_terms.json`, merged and
grounding-checked in-line). Fusion via the existing
`methods.discovery.fusion.reciprocal_rank_fusion` (RRF k=60, top-30,
identical to `fused_sugd_llm`'s construction). Scored via
`experiments/exp04_injection_ablation/score_dynamic.py --glossary
fused_sugd_gemini` / `fused_sugd_claude` (glossaries newly registered in
that script, tau=0.01/beta=100, identical to every other dynamic-policy
condition). Run 2026-08-28 ~11:07–14:38, both glossaries in parallel, one
per GPU, ~100s/session under mutual contention (each alone would be
faster). Results:
`experiments/exp04_injection_ablation/results/dynamic_fused_sugd_{gemini,claude}_tau0.01_beta100.0_2026-08-28_11-07-04.json`.
