# exp02b — Fusion Ablation: Which Input Method Drags Fusion Down? (follow-up)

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

Direct follow-up to two independent findings that fusion underperforms
SUGD alone (`exp04b_fusion_vs_sugd_under_dynamic_policy.md`,
`exp05_coldstart_analysis.md`): neither isolated *why*. This experiment
does: fuse SUGD with only one of its two additional input methods at a
time (TF-IDF extraction, LLM-based proposal), same RRF (k=60) rule, same
top-30 cutoff, scored under prompt-only injection (matching exp02's
original methodology — this is a scoped diagnostic, not a repeat of the
full ranking+dynamic-injection comparison).

## Result: TF-IDF is the problem, LLM-proposal is not

| Condition | TermAcc | COMET-Kiwi | BLEU | chrF | Δ vs. baseline (p) |
| --- | --- | --- | --- | --- | --- |
| SUGD alone | 0.8524 (1374/1612) | 0.5252 | 16.74 | 59.14 | -0.0062 (p=0.2528, n.s.) |
| **SUGD + LLM-proposal only** | **0.8532** (1650/1934) | **0.5293** | 16.72 | 59.16 | -0.0022 (**p=0.6498, n.s. — best of all 4**) |
| Fused (all 3 methods, this thesis) | 0.8162 (2074/2541) | 0.5183 | 16.63 | 59.15 | -0.0132 (p=0.0530, borderline) |
| **SUGD + TF-IDF only** | 0.8174 (2118/2591) | **0.5110 (worst of all 4)** | 16.64 | 59.15 | -0.0204 (**p=0.0038 — only clearly significant cost**) |

**SUGD + LLM-proposal essentially matches or slightly exceeds SUGD alone
on every metric** — TermAcc marginally higher (0.8532 vs. 0.8524),
COMET-Kiwi marginally higher (0.5293 vs. 0.5252), and it has the
smallest, least-significant quality cost of any of the four conditions
tested (p=0.65). Combining SUGD with LLM-proposal via RRF does not hurt.

**SUGD + TF-IDF is the worst-performing condition of the four** — lower
COMET-Kiwi than even the full 3-method fusion (0.5110 vs. 0.5183), and
the *only* condition whose translation-quality cost against baseline is
clearly, conventionally significant (p=0.0038, an order of magnitude
more significant than the full fusion's own borderline p=0.053).

## Reading this result

This turns "fusion doesn't earn its complexity" (already established)
into an actual explanation, not just a negative result. Two things are
now clear that weren't before:

1. **The RRF combination rule itself is not inherently the problem.**
   SUGD + LLM-proposal, combined via the exact same RRF (k=60) rule as
   the full fusion, performs just as well as SUGD alone. If RRF itself
   were diluting signal regardless of input quality, this pairing should
   also show a cost — it doesn't.
2. **TF-IDF's candidates are specifically responsible for fusion's
   underperformance.** Every metric gets worse when TF-IDF is added to
   SUGD, and the effect is large enough to produce fusion's only clearly
   significant translation-quality cost of any discovery condition
   tested in this thesis. The full 3-method fusion's numbers sit almost
   exactly where SUGD+TF-IDF's do (TermAcc 0.8162 vs. 0.8174, COMET-Kiwi
   0.5183 vs. 0.5110), consistent with TF-IDF's negative contribution
   dominating over LLM-proposal's neutral one.

A plausible mechanism, not tested directly here: TF-IDF surfaces terms
that are *corpus-relative-rare* (distinctive against this evaluation
subset's other 125 sessions, Ch.5 §5.3's own stated limitation) rather
than genuinely domain-critical — a term can score highly by being an
idiosyncratic word choice in one session's own transcript without being
a term whose correct rendering actually matters for translation quality.
Injecting such terms still consumes prompt budget and can bias the
decoder toward vocabulary that isn't actually helpful, at real cost.
LLM-based proposal, by contrast, is asked directly to propose *likely
domain-specific or difficult terms* (Ch.5 §5.4) — a more targeted
selection criterion that may simply produce better candidates on
average, independent of the fusion mechanism.

## Implication for the thesis's architecture

This result suggests a concrete, actionable revision worth stating in
Ch.9 (Discussion/Future Work): a 2-method fusion (SUGD + LLM-proposal),
dropping TF-IDF entirely, may be a better-performing "fusion" than the
current 3-method design — SUGD+LLM matches or beats SUGD alone on every
metric tested here, something the full 3-method fusion has not managed
in any configuration tested this session. This was not the original
motivation for including TF-IDF (Ch.5 §5.3 frames it as "independent of
Whisper's own uncertainty behavior... a useful counterweight to SUGD"),
and the conceptual argument for including it remains reasonable — this
result is about this specific corpus's measured outcome, not a claim
that TF-IDF extraction is a bad method in general.

## Reproducibility

`experiments/exp02_discovery_fusion/make_ablation_fusions.py` (pure CPU,
recombines already-computed raw SUGD/TF-IDF/LLM-proposal candidates via
RRF k=60, holding one method out at a time) generates
`data/glossaries/discovered/fused_sugd_tfidf/` and `fused_sugd_llm/`.
`experiments/exp02_discovery_fusion/score.py --conditions fused_sugd_tfidf`
/ `fused_sugd_llm` (one-line extension to `load_glossary_terms`), 126
sessions each, prompt-only injection, one condition per GPU. Run
2026-08-24, 09:56-10:25.
