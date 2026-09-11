"""Rank fusion: combine SUGD, TF-IDF, and LLM-proposal candidate lists into
one fused glossary (thesis Ch.5 S5.5).

Concrete method chosen, answering the thesis's own open TODO
---------------------------------------------------------------
Ch.5 S5.5 leaves the fusion rule as an explicit author decision: "for
example reciprocal rank fusion or a weighted combination... has not been
finalized." **Reciprocal Rank Fusion (RRF)** is used here:

    RRF(term) = sum over methods m that rank `term`, of  1 / (k + rank_m(term))

with the standard constant `k = 60` (from Cormack et al., 2009, the paper
that introduced RRF for combining ranked lists — chosen because it is
widely used unmodified in IR/fusion literature, not tuned per-dataset).

RRF is chosen over a weighted score combination for two reasons specific
to this thesis's three discovery methods: (1) the three methods' raw
scores are not on comparable scales or distributions (SUGD's combined
entropy/disagreement score, TF-IDF's sublinear-TF-weighted score, and the
LLM's binary "did/didn't propose this term" — there is no principled way
to weight-average these directly without further calibration this thesis
has not done); RRF only needs each method's *rank ordering*, sidestepping
that problem entirely. (2) RRF's rank-only requirement naturally
accommodates the LLM proposal method, which returns an unordered set with
no numeric score at all — every proposed term is given the same input
rank position (by list order, or tied at rank 1 if genuinely unordered),
rather than requiring an artificial confidence score be invented for it.

A term appearing in more than one method's list accumulates a higher RRF
score than one appearing in only one, which is the fusion behavior Ch.5
S5.1 argues for directly: "terms proposed by more than one method
independently are more likely to be genuine domain terms."
"""

from __future__ import annotations

from collections import defaultdict

RRF_K = 60


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[str]],
    k: int = RRF_K,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked term lists via RRF.

    Args:
        ranked_lists: {method_name: [term1, term2, ...]}, each list
            already sorted best-first (e.g. SUGD candidates by score
            descending, TF-IDF terms by score descending, LLM-proposed
            terms in whatever order the model returned them).
        k: RRF constant, default 60 (Cormack et al., 2009).

    Returns: [(term, fused_score), ...] sorted by descending fused score.
    Terms are compared after lowercasing/stripping so minor casing
    differences across methods don't fragment the same term into two
    separate fusion entries.
    """
    scores: dict[str, float] = defaultdict(float)
    canonical: dict[str, str] = {}  # normalized -> first-seen surface form

    for terms in ranked_lists.values():
        for rank, term in enumerate(terms, start=1):
            norm = term.strip().lower()
            if not norm:
                continue
            canonical.setdefault(norm, term.strip())
            scores[norm] += 1.0 / (k + rank)

    fused = [(canonical[norm], score) for norm, score in scores.items()]
    fused.sort(key=lambda x: x[1], reverse=True)
    return fused


def weighted_rank_fusion(
    ranked_lists: dict[str, list[str]],
    weights: dict[str, float],
    k: int = RRF_K,
) -> list[tuple[str, float]]:
    """Weighted RRF -- exp08 (2026-08-25), automatic per-method weighting.

    Same rank-only mechanism as `reciprocal_rank_fusion` (each method's
    raw scores stay incomparable, so only rank position is used), but
    each method's contribution is scaled by a `weights[method_name]`
    factor before summing:

        WRRF(term) = sum over methods m of  weights[m] / (k + rank_m(term))

    A weight of 0 removes a method's influence entirely without needing
    to special-case "drop this method" in calling code -- the calibration
    procedure in `experiments/exp08_weighted_fusion/` searches this
    weight space directly on a held-out calibration split rather than
    hand-setting weights, answering the open question this thesis's own
    original RRF design deferred (equal, untuned weighting via plain
    rank position). Does not replace `reciprocal_rank_fusion`, which
    remains what every other experiment in this thesis uses --
    equivalent to `weighted_rank_fusion` with all weights equal to 1.0.
    """
    scores: dict[str, float] = defaultdict(float)
    canonical: dict[str, str] = {}

    for method, terms in ranked_lists.items():
        w = weights.get(method, 1.0)
        for rank, term in enumerate(terms, start=1):
            norm = term.strip().lower()
            if not norm:
                continue
            canonical.setdefault(norm, term.strip())
            scores[norm] += w / (k + rank)

    fused = [(canonical[norm], score) for norm, score in scores.items()]
    fused.sort(key=lambda x: x[1], reverse=True)
    return fused


def fuse_candidates(
    sugd_candidates: list,
    tfidf_candidates: list[tuple[str, float]],
    llm_terms: list[str],
    top_n: int = 30,
) -> list[tuple[str, float]]:
    """Convenience wrapper: fuse the three discovery methods' native output types.

    `sugd_candidates` are `SUGDCandidate` objects (already score-sorted by
    the caller), `tfidf_candidates` are (term, score) pairs, `llm_terms`
    is a plain list in the LLM's returned order.
    """
    ranked_lists = {
        "sugd": [c.word for c in sugd_candidates],
        "tfidf": [t for t, _ in tfidf_candidates],
        "llm": list(llm_terms),
    }
    return reciprocal_rank_fusion(ranked_lists)[:top_n]
