"""ASR-side ranking proxy: word error rate (thesis Ch.7 S7.3 "ASR-side
ranking (WER proxy)").

Ranks candidate terms by whether the *unbiased baseline ASR transcript*
already recognized them correctly — a term the baseline transcript is
missing is exactly the kind of term an ASR-side WER-style signal would
flag as worth biasing. This is a simple, training-free proxy for "is this
term hard for the recognizer," deliberately not a reimplementation of
Hou et al.'s trained scorer network (see Ch.2 S2.7.4, Ch.6 S6.1.3 for why
that would be a much heavier undertaking) — it exists to isolate what
*any* ASR-side signal costs relative to measured translation impact
(COMET-Kiwi delta, `comet_kiwi_delta.py`), not to match a specific paper.
"""

from __future__ import annotations

from dataclasses import dataclass

from methods.eval.normalization import normalize_epic_transcript


@dataclass
class WERRankedTerm:
    term: str
    score: float  # 1.0 = missing from baseline ASR (high priority), 0.0 = already recognized


def rank_by_asr_wer(terms: list[str], baseline_asr_transcript: str) -> list[WERRankedTerm]:
    """Rank terms by whether the baseline (unbiased) ASR transcript missed them.

    Binary signal per term: 1.0 if the (normalized) term does not appear
    as a substring of the (normalized) baseline transcript, 0.0 if it
    does. Ties (multiple terms with the same score) preserve the input
    glossary's original order, which is the fused/RRF order upstream.
    """
    normalized_transcript = normalize_epic_transcript(baseline_asr_transcript).lower()
    ranked = []
    for term in terms:
        norm_term = normalize_epic_transcript(term).lower().strip()
        missing = norm_term not in normalized_transcript
        ranked.append(WERRankedTerm(term=term, score=1.0 if missing else 0.0))
    # Stable sort: score descending, original order preserved for ties.
    return sorted(ranked, key=lambda t: -t.score)
