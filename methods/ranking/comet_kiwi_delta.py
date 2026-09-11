"""COMET-Kiwi delta ranking: rank candidates by measured translation
impact (thesis Ch.6 S6.1.2).

Answers the thesis's own open TODO on the at-scale computation procedure:
delta is measured **per-utterance**, one candidate term at a time, by
running the cascade twice, once with that single term prompt-injected,
once without any injection at all (the exp01 baseline), and taking the
COMET-Kiwi difference between the two resulting translations. This is
the direct, unapproximated version of the procedure described in Ch.6 —
not a cheaper stand-in — computed here on the top-N fused candidates per
session (N configurable, default 6) rather than the full ~30-term fused
list, purely as a compute-budget scope decision for this experiment,
not a change to the definition of the delta itself: N=6 x 126 sessions
x 2 decodes (with/without) is already ~1500 cascade runs, roughly the
same order of compute as the full exp01 baseline pass.
"""

from __future__ import annotations

from dataclasses import dataclass

from methods.cascade.pipeline import run_cascade
from methods.cascade.whisper_asr import WhisperDecodeConfig
from methods.eval.comet_kiwi import corpus_comet_kiwi
from methods.eval.normalization import normalize_epic_transcript
from methods.injection.prompt_biasing import build_prompt

DEFAULT_TOP_N = 6


@dataclass
class DeltaRankedTerm:
    term: str
    score: float  # measured COMET-Kiwi delta (with term injected - without)


def rank_by_comet_kiwi_delta(
    audio_path: str,
    source_normalized: str,
    baseline_mt_output: str,
    baseline_comet_kiwi: float,
    candidate_terms: list[str],
    tokenizer,
    device: str = "cuda",
    top_n: int = DEFAULT_TOP_N,
) -> list[DeltaRankedTerm]:
    """Rank the top-N fused candidates by their measured, per-term COMET-Kiwi delta.

    Args:
        audio_path: session audio.
        source_normalized: normalized Spanish source transcript (for COMET-Kiwi scoring).
        baseline_mt_output: this session's exp01 baseline (no-injection) MT output — reused
            rather than recomputed, since it's identical across every candidate term's
            "without injection" arm.
        baseline_comet_kiwi: this session's exp01 baseline COMET-Kiwi score — reused for
            the same reason.
        candidate_terms: fused glossary, best-first (RRF order); only the first `top_n` are
            scored (see module docstring for why).
    """
    terms = candidate_terms[:top_n]
    results: list[DeltaRankedTerm] = []

    for term in terms:
        prompt = build_prompt([term], tokenizer)
        cascade_result = run_cascade(
            audio_path,
            whisper_config=WhisperDecodeConfig(initial_prompt=prompt),
            device=device,
        )
        with_term_kiwi = corpus_comet_kiwi(
            [source_normalized], [cascade_result.mt_output], normalize=False,
            gpus=1 if device.startswith("cuda") else 0, device=device,
        )["system_score"]
        delta = with_term_kiwi - baseline_comet_kiwi
        results.append(DeltaRankedTerm(term=term, score=delta))

    results.sort(key=lambda t: t.score, reverse=True)
    return results
