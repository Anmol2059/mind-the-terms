"""TermAcc: occurrence-counted domain-term recall against the interpreter
reference (thesis Ch.3 S3.3.3).

This is the metric the whole thesis is organized around: of the domain
terms present in the interpreter reference, the fraction correctly
rendered in the system's English output. exp01's baseline numbers
(TermAcc 0.020 cascade / 0.030 SeamlessM4T v2) are the empirical
motivation for every other experiment.

Reuses the occurrence-counted glossary-recall implementation in
`scripts/common/metrics.term_acc` (originally written for ASR-vs-gold-
transcript matching; the matching logic is identical for MT-output-vs-
interpreter-reference, just applied to English text on both sides here).
The only addition in this module is applying EPIC normalization
(`methods/eval/normalization.py`) before matching, since raw EPIC
reference transcripts carry pause/mispronunciation/truncation markers
that would otherwise count as spurious token breaks.
"""

from __future__ import annotations

from methods.eval.normalization import normalize_epic_transcript
from scripts.common.metrics import TermAccResult, term_acc as _term_acc_raw


def term_acc(
    references: list[str],
    hypotheses: list[str],
    glossary: list[str],
    normalize: bool = True,
) -> TermAccResult:
    """TermAcc over a batch of (interpreter reference, system output) pairs.

    Args:
        references: interpreter reference transcripts (English), one per
            utterance/segment. Raw EPIC text unless `normalize=False`.
        hypotheses: system output (cascade or SeamlessM4T v2 translation),
            same order/length as `references`.
        glossary: domain terms to score recall over. Terms absent from a
            given reference are simply not counted for that segment.
        normalize: apply EPIC transcript-convention stripping to
            `references` before matching. Hypotheses are not expected to
            contain EPIC markers (they're model output) but are passed
            through the same normalizer for symmetry/safety.
    """
    if normalize:
        references = [normalize_epic_transcript(r) for r in references]
        hypotheses = [normalize_epic_transcript(h) for h in hypotheses]
    return _term_acc_raw(references, hypotheses, glossary)
