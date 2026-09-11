"""Composite score combining all five protocol metrics (thesis Ch.3 S3.3.5).

Finalized as the equal-weighted mean of the five scale-normalized metrics
(Ch.3 S3.3.5): with no evidence that any one metric should outweigh
another, and with COMET-Kiwi's special standing (Ch.3 S3.4) expressed by
treating it as the primary metric when metrics disagree rather than by a
heavier composite weight, equal weighting is the simplest defensible
choice. On the current baseline (`results/tables/exp01_baseline.md`) this
gives Composite 0.558 for the cascade and 0.443 for SeamlessM4T v2
(Table 1.1 / Table 7.1 in the thesis).

`normalize_metric_scale` exists because the five metrics live on
different, non-comparable scales (BLEU/chrF: 0-100, TermAcc/COMET-DA/
COMET-Kiwi: roughly 0-1 but COMET can go negative) — averaging raw values
would let BLEU/chrF dominate purely from scale, not from any deliberate
weighting choice.
"""

from __future__ import annotations

from dataclasses import dataclass

# BLEU and chrF report on a 0-100 scale; everything else is ~0-1.
_HUNDRED_SCALE_METRICS = {"bleu", "chrf"}


@dataclass
class CompositeWeights:
    """Equal weighting across the five metrics, per Ch.3 S3.3.5."""

    comet_da: float = 0.2
    comet_kiwi: float = 0.2
    term_acc: float = 0.2
    bleu: float = 0.2
    chrf: float = 0.2

    def __post_init__(self) -> None:
        total = self.comet_da + self.comet_kiwi + self.term_acc + self.bleu + self.chrf
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"CompositeWeights must sum to 1.0, got {total}")


def normalize_metric_scale(name: str, value: float) -> float:
    """Fold a metric's native scale down to roughly [0, 1] for averaging."""
    return value / 100.0 if name in _HUNDRED_SCALE_METRICS else value


def composite_score(
    comet_da: float,
    comet_kiwi: float,
    term_acc: float,
    bleu: float,
    chrf: float,
    weights: CompositeWeights | None = None,
) -> float:
    """Composite score: equal-weighted mean of the five scale-normalized metrics."""
    w = weights or CompositeWeights()
    return (
        w.comet_da * normalize_metric_scale("comet_da", comet_da)
        + w.comet_kiwi * normalize_metric_scale("comet_kiwi", comet_kiwi)
        + w.term_acc * normalize_metric_scale("term_acc", term_acc)
        + w.bleu * normalize_metric_scale("bleu", bleu)
        + w.chrf * normalize_metric_scale("chrf", chrf)
    )
