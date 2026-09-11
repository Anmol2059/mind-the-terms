# exp09 — Round-Trip Consistency as a Discovery Signal: Does It Catch What SUGD Can't?

Not one of the thesis's originally planned 5 experiments — built directly
from advisor feedback (Luis F. D'Haro). Real-time interpreting suggestion:
"you could ask another model... to read the sentence... and tell it that
it contains errors, so it can provide alternative paraphrases." This
experiment builds a training-free version of that idea for the discovery
stage specifically, targeting a failure mode verified to be structurally
invisible to SUGD.

## Why SUGD can't catch this

SUGD's two signals — token-level entropy and multi-sample decoding
disagreement — both measure Whisper's uncertainty about **itself**: how
spread its own probability mass is, or how much it disagrees with itself
across resampled decodes. Both require the model to show some instability
at the decoding step. If a model is **confidently wrong** — a sharply
peaked wrong answer that stays the same across resamples — entropy stays
low and disagreement stays at zero, and SUGD never flags it. This was
verified directly against the thesis's own Bradbourn/Bradburn worked
example: SUGD's catch there only worked because the model wasn't fully
confident (different samples produced different spellings). A model that
commits fully to one wrong word is invisible to both of SUGD's signals,
no matter how they're tuned.

## The signal: round-trip translation consistency

Translate the Spanish ASR transcript to English (the pipeline does this
anyway), then translate that English back to Spanish via a new function,
`methods/cascade/nllb_mt.translate_back_to_spanish` (a separate,
non-mutating tokenizer instance reusing the same frozen NLLB weights —
the primary forward-translation tokenizer that every other experiment in
this thesis depends on is never touched). Compare the round-tripped
Spanish against the original transcript (word-level diff, same
`difflib` technique SUGD already uses internally). A word that
disappears, changes, or gets replaced by something semantically adjacent
across the round trip is a candidate — this probes translation
*consistency*, not decoding *confidence*, so it can in principle catch
exactly the case SUGD cannot: a model can be maximally confident and
still produce output that doesn't survive a round trip intact.

Entirely training-free: no new model, reuses the already-loaded NLLB
checkpoint. Discovery ran on all 126 sessions reusing exp01's
already-computed ASR+MT output (no new forward decode needed), in about
15 minutes total.

## Fusion and scoring

Fused with SUGD+LLM-proposal (this session's best-performing 2-method
fusion) via RRF, in TF-IDF's former slot —
`data/glossaries/discovered/fused_sugd_llm_roundtrip/`. Scored through
the identical ranking-plus-dynamic-injection pipeline used for every
other condition in this chapter (τ=0.01, β=100).

## Result: worse than SUGD+LLM alone on every metric measured

**Correction, 2026-08-29 (exp22, `results/tables/exp22_grounded_rescore.md`)**:
every TermAcc figure below was originally computed against a term list
that includes candidates already in English — never genuinely translated
from Spanish, and so trivially easier to match against the English
reference — inflating the metric itself. Round-trip's own candidate pool
turned out to be the **most ungrounded of any condition measured**
(22.3% overall, 24.9% in the ranked-and-injected top-6), so this
correction moves its number more than any other condition in the thesis.
Numbers below are corrected; original (as-reported) values kept
alongside for transparency.

| Condition | TermAcc (corrected) | TermAcc (as reported) | COMET-Kiwi | Δ vs. baseline (p) | Degenerate |
| --- | --- | --- | --- | --- | --- |
| SUGD alone | 0.8277 | 0.8524 | 0.5230 | −0.0085 (p=0.1124) | 2/126 (1.6%) |
| Fused (3-method) | 0.7810 | 0.8087 | 0.5222 | −0.0093 (p=0.128) | 4/126 (3.2%) |
| **SUGD+LLM (2-method)** | **0.8261** | 0.8444 | **0.5267 (best)** | **−0.0047 (p=0.3436, best)** | 4/126 (3.2%) |
| RAGM | 0.8352 (now **highest** of the four in this table) | 0.8469 | 0.5196 (worst) | −0.0119 (p=0.019, does not survive FDR — see exp19) | — |
| **SUGD+LLM+roundtrip** | **0.7758** | 0.8169 | 0.5201 | −0.0113 (p=0.0656, borderline) | 5/126 (4.0%) |

Adding round-trip consistency to the fusion, replacing TF-IDF, is not an
improvement over SUGD+LLM: corrected TermAcc drops from 0.8261 to 0.7758
(a regression of 0.0503 — **larger than the originally reported
regression of 0.0275**, since round-trip's candidates carried more of
the ungrounded-term inflation than SUGD+LLM's own, so removing that
inflation widens the gap rather than narrowing it). COMET-Kiwi drops from
0.5267 to 0.5201 (unaffected by this correction), and the quality cost
moves from clearly non-significant (p=0.34) to borderline (p=0.0656,
just above the conventional 0.05 threshold). The degenerate-repetition
rate also ticked up slightly (4.0% vs. 3.2%). **The experiment's headline
conclusion — round-trip consistency, as implemented here, does not earn
its place in the fusion — is unaffected by the correction and is in fact
somewhat strengthened by it.**

## Reading this result honestly

This does not mean round-trip consistency is a bad *idea* — the
motivating diagnosis (SUGD structurally cannot detect confidently-wrong
transcriptions) is verified and real. What this result shows is that
**this specific implementation's candidates are not, on net, more useful
to inject than the terms they crowd out**. A concrete, already-flagged
limitation likely explains why: round-trip divergence catches *any*
translation inconsistency, not specifically domain-relevant ones. Manual
inspection of the discovered candidates during smoke-testing found real
content words ("precisamente," "organismo," "comercio") mixed with
ordinary, non-technical words that simply didn't survive round-trip
translation as a natural consequence of paraphrase variation ("entonces,"
"bien," "hace") — synonym substitution during back-translation, not
evidence the word was ever mistranscribed. Unlike SUGD (which targets
words the model struggled to decode) or LLM-proposal (which targets
words a language model expects given the topic), round-trip consistency
has no built-in preference for domain-relevant vocabulary — it flags
translation drift wherever it occurs, and ordinary function-adjacent
words drift under round-trip translation just as often as genuine
terminology does. This is the same class of problem TF-IDF had
(corpus-relative-rare rather than genuinely domain-critical, per
`results/tables/exp02b_fusion_ablation.md`), via a different mechanism.

**A concrete next step, not attempted here**: restrict round-trip
candidates to words that are also flagged by at least one other signal
(SUGD or LLM-proposal) before injection — i.e. use round-trip divergence
as a *confirming* signal for words already suspected on other grounds,
rather than as an independent source of new candidates. This would test
whether round-trip consistency's real value is in *validating* existing
candidates (closer to Luis's original framing — a second opinion on
an already-flagged sentence) rather than *discovering* new ones on its
own, which this experiment shows it is not well-suited for in its
current form.

## Reproducibility

`methods/discovery/roundtrip/roundtrip.py`,
`methods/cascade/nllb_mt.py`'s `translate_back_to_spanish`,
`experiments/exp09_roundtrip/discover.py` (discovery, all 126 sessions),
`experiments/exp09_roundtrip/make_fusion_glossary.py` (RRF fusion).
Scored via `experiments/exp04_injection_ablation/score_dynamic.py
--glossary fused_sugd_llm_roundtrip --tau 0.01 --beta 100.0`, sharded
across both GPUs, run 2026-08-27 ~14:00–16:53 (alongside a concurrent
peer-session job sharing both GPUs; both checkpoint+retry wrapped, no
crashes). Combined via `finalize_dynamic.py`. Result file:
`experiments/exp04_injection_ablation/results/dynamic_fused_sugd_llm_roundtrip_tau0.01_beta100.0_2026-08-27_16-53-32.json`.
