"""BLEU and chrF (thesis Ch.3 S3.3.4).

Retained for comparability with the wider MT literature, but per Ch.3 S3.2
neither is treated as primary in this thesis: EPIC's references are live
interpreter output (paraphrased, compressed, deliberately non-literal), so
a reference-based n-gram overlap metric penalizes a system for not
reproducing choices the interpreter reference itself was never trying to
make literally. COMET-Kiwi (`methods/eval/comet_kiwi.py`) is the metric
this thesis leans on when a single number is needed.

Uses sacrebleu (the standard implementation both metrics originate from).
EPIC transcript-convention markers are stripped before scoring, same as
every other metric in this package.
"""

from __future__ import annotations

import sacrebleu

from methods.eval.normalization import normalize_epic_transcript


def corpus_bleu(references: list[str], hypotheses: list[str], normalize: bool = True) -> float:
    """Corpus-level BLEU, sacrebleu defaults (13a tokenizer)."""
    if normalize:
        references = [normalize_epic_transcript(r) for r in references]
        hypotheses = [normalize_epic_transcript(h) for h in hypotheses]
    return sacrebleu.corpus_bleu(hypotheses, [references]).score


def corpus_chrf(references: list[str], hypotheses: list[str], normalize: bool = True) -> float:
    """Corpus-level chrF (character n-gram F-score), sacrebleu defaults."""
    if normalize:
        references = [normalize_epic_transcript(r) for r in references]
        hypotheses = [normalize_epic_transcript(h) for h in hypotheses]
    return sacrebleu.corpus_chrf(hypotheses, [references]).score
