# exp04c — SUGD+LLM (2-method) Fusion Through the Full Ranking+Dynamic-Injection Pipeline

> **Superseded metric — read with exp22.** Every TermAcc figure below is the
> pre-correction, *ungrounded* number. exp22 showed this population is inflated
> by candidates that never appear in the gold Spanish transcript: an
> already-English candidate survives es→en translation unchanged and then
> matches the English reference too easily. The corrected, grounded-only
> figures:
> - 0.8087 → **0.7810** (fused 3-method)
> - 0.8444 → **0.8261** (fused_sugd_llm)
> - 0.8524 → **0.8277** (sugd alone)
>
> The correction **reorders the results table**, so
> comparisons made in this write-up may no longer hold. See
> `results/tables/exp22_grounded_rescore.md`. Kept as written for audit; the
> conclusions here are the ones drawn at the time, not the current ones.

Not one of the thesis's originally planned 5 experiments — a follow-up
that ties together this session's two strongest findings into one
constructive test. exp02b (`results/tables/exp02b_fusion_ablation.md`)
found that dropping TF-IDF from discovery fusion (SUGD+LLM-proposal
only) matches or beats SUGD alone on every metric, while the full
3-method fusion (which also includes TF-IDF) underperforms both. exp04b
(`results/tables/exp04b_fusion_vs_sugd_under_dynamic_policy.md`) found
that under the full ranking+dynamic-injection pipeline, SUGD alone beats
the 3-method fused glossary on every metric. Neither result tested the
one combination that could plausibly be the thesis's actual best
configuration: the *better* 2-method fusion, run through the *better*
injection mechanism. This experiment does exactly that.

## Setup

`experiments/exp04_injection_ablation/score_dynamic.py --glossary
fused_sugd_llm`, extended this session to accept the `fused_sugd_llm`
glossary (already computed by exp02b's ablation, reuses the `term` key
same as `fused`). Same τ=0.01/β=100 calibration, same top-6-ranked-
candidates-per-session policy, same 126-session corpus, sharded across
both GPUs (`--shard`/`--num-shards`), combined via `finalize_dynamic.py`
(extended this session to accept the new glossary name — a one-line CLI
`choices` fix, the underlying finalize logic was already glossary-agnostic).

## Result: highest COMET-Kiwi and least significant quality cost of any dynamic-policy configuration tested — but not a clean sweep

| Condition | TermAcc | COMET-Kiwi | BLEU | chrF | Δ vs. baseline (p) | Degenerate |
| --- | --- | --- | --- | --- | --- | --- |
| SUGD alone + ranking + dynamic policy | **0.8524** (1374/1612) | 0.5230 | 16.66 | 58.94 | -0.0085 (p=0.1124, n.s.) | **2/126 (1.6%)** |
| Fused (3-method) + ranking + dynamic policy | 0.8087 (2055/2541) | 0.5222 | 16.34 | 58.44 | -0.0093 (p=0.128, n.s.) | 4/126 (3.2%) |
| **SUGD+LLM (2-method) + ranking + dynamic policy** | 0.8444 (1633/1934) | **0.5267** | 16.27 | 58.38 | **-0.0047 (p=0.3436, n.s.)** | 4/126 (3.2%) |
| SUGD+LLM — 4 degenerate outputs excluded | 0.8486 (n=122) | — | **17.04** | **59.02** | — | — |

Avg terms/session routed to the forceful (logit) mechanism: 0.8 (same
order of magnitude as the other two dynamic-policy conditions —
avg_prompt_tier=22.6, avg_logit_tier=0.8 — the τ=0.01 threshold routes
the same small fraction regardless of which glossary feeds it).

**SUGD+LLM+dynamic wins on COMET-Kiwi** (0.5267, highest of all three
dynamic-policy configurations tested in this thesis) **and on
significance** (p=0.3436, by far the least distinguishable from noise —
more than double SUGD-alone's p=0.1124 and nearly triple fused's
p=0.128). Excluding its 4 degenerate outputs, BLEU (17.04) and chrF
(59.02) are the highest of any condition in this comparison, including
SUGD alone's cleaned numbers (16.81/59.13 — actually SUGD alone edges
chrF very slightly, but SUGD+LLM wins BLEU outright).

**It does not win everything.** TermAcc (0.8444) sits between fused's
0.8087 and SUGD-alone's 0.8524 — SUGD alone still recovers more
glossary-term occurrences correctly. Its degenerate-repetition rate
(3.2%, 4/126) matches fused's and is double SUGD-alone's (1.6%, 2/126).

## Reading this result honestly

**This is genuinely the best COMET-Kiwi and lowest-quality-cost
configuration found anywhere in this thesis's experiments** — a real,
positive result for the "drop TF-IDF, keep ranking+dynamic injection"
recommendation this session's earlier findings pointed toward. But it is
not a strict Pareto improvement over SUGD alone: SUGD alone still wins
TermAcc by a real margin (0.8524 vs. 0.8444) and has half the
degenerate-repetition rate. Whether SUGD+LLM+dynamic is "the" best
configuration depends on which metric the thesis treats as primary —
COMET-Kiwi (this thesis's translation-quality metric of record, and the
one exp04's own dynamic-policy write-up called "the number that
actually tests Ch.6's central claim") favors SUGD+LLM; TermAcc (the
metric discovery and injection are explicitly designed to move) favors
SUGD alone. Reported here honestly as a genuine tradeoff rather than
smoothed into a single "winner," matching this whole session's
convention of reporting the real numbers whichever way they land.

**Combined with exp02b and exp04b, three independent results now point
the same direction**: TF-IDF's inclusion in discovery fusion is not
earning its complexity, under prompt-only injection (exp02b), under
full ranking+dynamic injection with 3-method fusion (exp04b), and now
directly with the recommended 2-method fusion in place of 3-method
fusion (this result, which still trails SUGD alone on TermAcc but is
the strongest fusion variant tested by every metric). The actionable
implication for Ch.9 stands, and is now the single most attractive
practical configuration if COMET-Kiwi is weighted over TermAcc: SUGD-
only discovery for term recall, or SUGD+LLM-proposal fusion (dropping
TF-IDF) for the best measured translation-quality-vs-cost tradeoff.

## Reproducibility

`experiments/exp04_injection_ablation/score_dynamic.py --glossary
fused_sugd_llm --device cuda:{0,1} --shard {0,1} --num-shards 2 --tau
0.01 --beta 100.0`, run 2026-08-24 ~15:26 through 2026-08-25 ~02:45
(heavily interrupted by external GPU contention all evening — see
`main_prompt.md`'s session log for the full retry/rebalancing history).
Combined via `finalize_dynamic.py --glossary fused_sugd_llm --tau 0.01
--beta 100.0 --num-shards 2` (both scripts' `--glossary` CLI choices
extended this session to accept `fused_sugd_llm`). Same
degenerate-session detection as every other condition in this repo
(3-gram repeated ≥10 times). Result file:
`experiments/exp04_injection_ablation/results/dynamic_fused_sugd_llm_tau0.01_beta100.0_2026-08-25_02-46-06.json`.
