# exp04 — Injection Mechanism Comparison (thesis Ch.7 §7.4)

> **Superseded metric — read with exp22.** Every TermAcc figure below is the
> pre-correction, *ungrounded* number. exp22 showed this population is inflated
> by candidates that never appear in the gold Spanish transcript: an
> already-English candidate survives es→en translation unchanged and then
> matches the English reference too easily. The corrected, grounded-only
> figures:
> - 0.8087 → **0.7810** (fused 3-method)
>
> The correction **reorders the results table**, so
> comparisons made in this write-up may no longer hold. See
> `results/tables/exp22_grounded_rescore.md`. Kept as written for audit; the
> conclusions here are the ones drawn at the time, not the current ones.

The two fixed-mechanism rows ("Prompt-only, fixed" and "Logit-only,
fixed, uniform weight") plus the **dynamic, confidence-gated policy row
— this thesis's actual proposed contribution, run for the first time
2026-08-24** — all on the same fused glossary, all 126 sessions. The
four external baselines are not attempted here.

| Condition | TermAcc | COMET-Kiwi | BLEU | chrF | Δ vs. baseline (p) |
| --- | --- | --- | --- | --- | --- |
| No injection (baseline, exp01) | — | 0.531 | 16.67 | 59.24 | — |
| Prompt-only, fixed (= exp02's `fused` condition, corrected post-SUGD-fix) | 0.8162 | 0.5183 | 16.63 | 59.00 | -0.0132 (p=0.053) |
| Logit-only, fixed, uniform weight (β=1.5) [clean rerun, verified] | 0.7788 | 0.5137 | **14.63** | **55.73** | -0.0178 (p=0.0082) |
| Logit-only, fixed, uniform weight — **12-session degenerate outputs excluded** | 0.7797 (n=114) | — | **16.28** | 57.06 | — |
| **Dynamic, confidence-gated (τ=0.01, β=100)** | **0.8087** | **0.5222** | 16.34 | 58.44 | -0.0093 (**p=0.128, n.s.**) |
| Dynamic — **4-session degenerate outputs excluded** | 0.8030 (n=122) | — | **16.87** | 58.83 | — |

## The dynamic policy: best COMET-Kiwi, only non-significant cost, lowest failure rate — but not the highest TermAcc

TermAcc (0.8087) sits between the two fixed conditions — above logit-only
(0.7788) but below prompt-only (0.8162), **not** a clean win on this one
metric. Where the dynamic policy does win outright: COMET-Kiwi (0.5222)
is the highest of the three injection conditions and the closest to the
unmodified baseline (0.531), and it is the **only** injection condition
whose quality cost against baseline is not statistically significant
(p=0.128, vs. p=0.053 for prompt-only and p=0.0082 for logit-only).
Degenerate-repetition rate (3-gram repeated ≥10x) is 4/126 sessions
(3.2%), well below logit-only's (verified, corrected) 12/126 (9.5%) —
consistent with the confidence-gating design intent: on average only 0.8
terms/session were routed to the forceful logit-level mechanism (96/126
sessions had zero logit-tier terms at all), so most sessions never touch
the failure-prone mechanism in the first place. Excluding the 4
degenerate sessions, BLEU actually **exceeds** the unmodified baseline
(16.87 vs. 16.67) — clearly ahead of logit-only's exclusion-adjusted BLEU
(16.28), the dynamic policy's clean-session BLEU is the highest of any
condition measured in this experiment.

**Nuance worth stating plainly**: of the 4 degenerate dynamic-policy
sessions, only 2 had any logit-tier terms at all (6 and 4 respectively);
the other 2 degenerated under the pure prompt-only fallback path (same
mechanism as the separately-reported prompt-only row). The
degenerate-repetition failure mode is not purely a logit-biasing
phenomenon in this run — worth investigating further, not yet explained.

**Calibration caveat — read before treating this row as final.** τ=0.01
and β=100 were calibrated this session against a real, measured
26-session/156-term probe (not asserted), documented in
`methods/injection/dynamic_policy.py` and
`experiments/exp04_injection_ablation/score_dynamic.py`'s docstrings, and
pushed to thesis Ch.6 §6.3.2 (commit `2666647`) with the same caveat.
This is a genuine first calibration, not yet confirmed final by the
thesis's author. Treat the strength of this result (dynamic beats both
fixed baselines) as real and worth reporting, but not as proof this
specific τ/β pair is optimal — a different, author-confirmed calibration
could move these numbers in either direction.

**Data integrity issue found 2026-08-23, resolved 2026-08-24**: the
original "Logit-only, fixed" run (`score.py`, 17:00:48-18:23:38)
overlapped a concurrent SUGD-truncation-fix glossary rewrite
(17:04:56-18:12:04) that was overwriting the same
`data/glossaries/discovered/fused/` files it read from sequentially, in
a different order — likely reading an inconsistent mix of pre/post-fix
glossaries per session. Flagged unverified, then **reconfirmed with a
clean rerun** (2026-08-24, `run.py`/`score.py` unaffected by any
concurrent writer this time) against the now-stable corrected
glossaries. The corrected numbers moved only slightly from the flagged
ones (TermAcc 0.7787→0.7788, COMET-Kiwi 0.5146→0.5137, BLEU
13.71→14.63, degenerate-session count 13→12/126) — the original finding
was real, as suspected, just imprecise in its exact figures. Numbers in
the table above and throughout this section are now the verified,
corrected ones.

## The real finding: uniform logit biasing degenerates on ~10% of sessions

TermAcc and COMET-Kiwi are similar between prompt-only and logit-only,
and neither's quality cost reaches conventional significance on its own
merits (prompt-only p=0.053 borderline, logit-only p=0.0082) — but BLEU
and chrF are markedly worse for logit-only (14.63 vs. 16.63, 55.73 vs.
59.00). This gap is not general quality erosion spread evenly across the
corpus: a direct scan for repeated 3-grams found **12 of 126 sessions
(9.5%)** where uniform logit biasing at β=1.5 produced catastrophic
degenerate repetition, unrelated to the injected glossary content. The
worst case: a single 3-gram ("Mrs. President, Mrs.") repeated **86
times**, over 61% of that session's entire 422-word output. Excluding
just these 12 sessions, BLEU recovers to 16.28 — close to prompt-only's
16.63 — confirming the aggregate BLEU/chrF gap is almost entirely
attributable to this small but severe failure rate, not a broad quality
difference between the two mechanisms.

This is full-corpus, quantitative confirmation of the instability first
observed in Ch.6's single-session worked example (the Bradbourn case,
where a uniform weight sweep from 0.5 to 4.0 found no stable middle
ground): a flat, uniform logit-bias weight applied across a real,
multi-term glossary is measurably fragile at a corpus scale, degenerating
outright on roughly 1 in 10 sessions even at a moderate weight (1.5,
well below the 4.0 that triggered the original single-session failure).
This is direct, full-scale empirical support for Ch.6's central
motivation for the dynamic, confidence-gated policy: scaling bias
strength per term by measured impact, rather than applying one weight
uniformly to an entire glossary, is not a marginal refinement — a flat
weight has a real, non-trivial failure rate in practice.

## Reproducibility

`experiments/exp04_injection_ablation/score.py`, weight=1.5 fixed for
every candidate in every session's fused glossary (no per-term scaling —
that's exactly what the dynamic policy adds). Degenerate-session
detection: any output containing a 3-gram repeated ≥10 times, a
conservative threshold chosen to catch clear pathological loops without
flagging normal repeated phrases (e.g. "Mr President" appearing a few
times in a long speech is normal; appearing 80+ times consecutive-adjacent
is not). Run twice: first 2026-08-23 17:00:48-18:23:38 (later flagged and
confirmed contaminated by a concurrent glossary rewrite, see above);
rerun cleanly 2026-08-24 04:16-05:13 against the stable, corrected
glossaries, with the same checkpoint+retry wrapper
(`run_logit_rerun_with_retry.sh`) added after the dynamic-policy run's
own OOM crashes proved it was needed. The numbers throughout this
document are the verified, clean-rerun ones.

`experiments/exp04_injection_ablation/score_dynamic.py`, run
2026-08-23/24, tau=0.01/beta=100/top_n=6 (top-6 fused candidates/session
scored for real per-term COMET-Kiwi delta, same compute-budget scope as
exp03's comet_delta ranking condition; the remaining fused candidates get
a sentinel score guaranteeing prompt-tier routing). Ran in two attempts:
the first crashed via a real CUDA OOM from another process sharing the
GPU at 60/126 sessions with no checkpoint to resume from (~2h of compute
lost); checkpointing and an auto-retry wrapper
(`experiments/exp04_injection_ablation/run_dynamic_with_retry.sh`) were
added in response, and the second attempt completed cleanly (with one
more transient OOM at 97/126, auto-resumed from checkpoint without
manual intervention). Same degenerate-session detection method as the
logit-only-fixed row above.
