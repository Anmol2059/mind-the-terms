"""Dynamic, confidence-gated injection policy (thesis Ch.6 S6.3).

Per ranked glossary term, not once for the whole glossary: terms with
score S_i <= tau get prompt-based biasing (cheap, lower-impact terms);
terms with S_i > tau get logit-level biasing at a strength scaled by
beta * S_i (forceful, reserved for the terms ranking highest on measured
translation impact). Motivated by two things: (1) prompt-based biasing is
documented to degrade on non-English source audio (Ch.2 S2.1.1,
Jogi et al. 2025), which is exactly this thesis's Spanish-source setting,
so the highest-impact terms are routed away from it; (2) direct evidence
gathered while building this module (see below) that a single flat logit
bias weight applied across an entire glossary is unstable.

Empirical motivation for per-term weight scaling, not just per-term
mechanism choice
-------------------------------------------------------------------------
Tested directly on a real EPIC utterance (a proper name, "Bradbourn",
mis-transcribed as "Bradburn" at baseline): prompt-based biasing with the
session's full 15-term fused glossary corrected it cleanly. Logit-level
biasing with the SAME 15-term glossary, swept at a uniform weight from
0.5 to 4.0, never found a stable middle ground — weights <= 2.0 left the
term uncorrected, weight 4.0 triggered a degenerate repetition loop
("señoras" repeated hundreds of times), unrelated to the target term
entirely. This is a real instance of the over-biasing failure mode the
thesis already names as a risk (Ch.6 S6.3.2, Ch.8 S8.6.4): applying one
flat weight to every term in a real, multi-term glossary simultaneously
is fragile in a way a single-term toy example does not reveal. Scaling
weight by measured per-term impact (beta * S_i) is a direct response:
only the terms with real evidence behind them get pushed hard, rather
than every term in the glossary competing for the same fixed bias budget.

tau and beta are NOT yet finalized (thesis Ch.6 S6.3.2 TODO) — this
module takes them as required arguments rather than guessing default
values, since picking a task-appropriate tau/beta needs the actual
distribution of ranked S_i scores from `methods/ranking/`, which does not
exist yet. Once that ranking stage runs, tau/beta should be chosen against
real score distributions, not asserted here.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RankedTerm:
    term: str
    score: float  # S_i, e.g. measured COMET-Kiwi delta from methods/ranking/


@dataclass
class InjectionPlan:
    prompt_terms: list[str]           # ranked, S_i <= tau
    logit_terms: list[str]            # S_i > tau
    logit_weights: list[float]        # beta * S_i, same order as logit_terms


MAX_LOGIT_WEIGHT = 2.5
"""Hard cap on any single term's beta * S_i logit weight.

Direct evidence for this cap, not a guessed number: the Bradbourn worked
example (Ch.6) found weight 4.0 triggers degenerate repetition on a
single term; exp04's full-scale flat-weight run (this repo,
`results/tables/exp04_injection_ablation.md`) found weight 1.5 applied
uniformly across ~17 terms/session already causes catastrophic
repetition loops on 13/126 sessions (10.3%). 2.5 sits below both observed
failure points, so a single outlier-high S_i cannot alone push a term's
weight into confirmed-dangerous territory, regardless of how beta is
tuned. This does not eliminate the risk documented in exp04 (multiple
simultaneous logit-biased terms can still compound even under the cap),
but removes the specific "one outlier score times a large beta" failure
mode from consideration.
"""


def plan_injection(
    ranked_terms: list[RankedTerm], tau: float, beta: float, max_weight: float = MAX_LOGIT_WEIGHT,
) -> InjectionPlan:
    """Split a ranked glossary into prompt-biased and logit-biased terms.

    Args:
        ranked_terms: glossary terms with their Stage 2 ranking score
            (thesis Ch.6 S6.1), best/highest-impact conceptually meaningful
            regardless of list order — routing is by score against `tau`,
            not by position.
        tau: confidence-gate threshold. Terms with score <= tau go to
            prompt-based biasing; > tau go to logit-level biasing.
        beta: logit-bias strength scaling constant (`beta * S_i`).
        max_weight: hard cap on beta * S_i per term (see MAX_LOGIT_WEIGHT
            docstring for the evidence behind the default). Pass a higher
            value only with a documented reason.
    """
    prompt_terms = [t.term for t in ranked_terms if t.score <= tau]
    logit_ranked = [t for t in ranked_terms if t.score > tau]
    logit_terms = [t.term for t in logit_ranked]
    logit_weights = [min(beta * t.score, max_weight) for t in logit_ranked]
    return InjectionPlan(prompt_terms=prompt_terms, logit_terms=logit_terms, logit_weights=logit_weights)


def apply_injection(
    audio_path: str,
    plan: InjectionPlan,
    device: str = "cuda",
) -> str:
    """Apply a dynamic injection plan to one audio file.

    Runs prompt-based biasing first (cheap, sets `initial_prompt`), then
    passes that transcript's context into a logit-biased decode for the
    higher-impact terms. Both mechanisms currently run on the transformers
    Whisper backend (see `logit_biasing.py` for why); a single combined
    decode pass applying both simultaneously is a possible future
    optimization, not implemented here, since the two mechanisms use
    different Whisper entry points in this repo (`methods/cascade/` for
    prompt biasing, direct `transformers` generate for logit biasing).
    """
    from transformers import WhisperProcessor

    from methods.cascade.whisper_asr import WhisperDecodeConfig, transcribe
    from methods.injection.logit_biasing import transcribe_with_bias
    from methods.injection.prompt_biasing import build_prompt

    if not plan.logit_terms:
        # Pure prompt case: no high-impact terms this session, skip the
        # second (logit-biased) decode entirely.
        if not plan.prompt_terms:
            return transcribe(audio_path, device=device)
        processor = WhisperProcessor.from_pretrained("openai/whisper-large-v3")
        prompt = build_prompt(plan.prompt_terms, processor.tokenizer)
        return transcribe(audio_path, config=WhisperDecodeConfig(initial_prompt=prompt), device=device)

    # Logit-level biasing subsumes the decode; prompt-tier terms are added
    # to the same logit-biased call at a low fixed weight rather than a
    # separate pass, since running two full decodes and merging their
    # output token-by-token is not a well-defined operation for ASR.
    all_terms = plan.logit_terms + plan.prompt_terms
    all_weights = plan.logit_weights + [min(plan.logit_weights, default=1.0) * 0.25] * len(plan.prompt_terms)
    return transcribe_with_bias(audio_path, all_terms, weights=all_weights, device=device)
