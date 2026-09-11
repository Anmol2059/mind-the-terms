"""COMET-DA (thesis Ch.3 S3.3.1): reference-based neural MT quality metric.

Predicts human direct-assessment quality judgments from (source, system
output, reference). Less brittle to legitimate paraphrase/compression than
BLEU, but still consults the reference, so it still partially inherits the
interpreter-reference mismatch problem (Ch.3 S3.2) that motivates leaning
on COMET-Kiwi (`comet_kiwi.py`, reference-free) as the more honest single
metric in this thesis's protocol.

Requires the `unbabel-comet` package (in requirements.txt) and downloads
the `Unbabel/wmt22-comet-da` checkpoint on first use (~/.cache, several GB
— not committed, not re-downloaded once cached). No fine-tuning is done;
the checkpoint is used as released.
"""

from __future__ import annotations

from functools import lru_cache

from methods.eval.normalization import normalize_epic_transcript

_MODEL_NAME = "Unbabel/wmt22-comet-da"


@lru_cache(maxsize=1)
def _load_model():
    from comet import download_model, load_from_checkpoint

    checkpoint = download_model(_MODEL_NAME)
    return load_from_checkpoint(checkpoint)


def corpus_comet_da(
    sources: list[str],
    references: list[str],
    hypotheses: list[str],
    normalize: bool = True,
    batch_size: int = 8,
    gpus: int = 1,
) -> dict:
    """Segment and corpus-level COMET-DA scores.

    Args:
        sources: Spanish source text per segment.
        references: interpreter reference (English) per segment.
        hypotheses: system output (English) per segment.
        normalize: strip EPIC transcript-convention markers from
            `references`/`hypotheses` first (sources are original-language
            speech transcripts and are not expected to carry these
            markers, but EPIC's source-side files can too, so both are
            normalized for consistency).

    Returns: dict with "system_score" (corpus-level) and "segment_scores"
        (one float per input triple, same order).
    """
    if normalize:
        sources = [normalize_epic_transcript(s) for s in sources]
        references = [normalize_epic_transcript(r) for r in references]
        hypotheses = [normalize_epic_transcript(h) for h in hypotheses]

    model = _load_model()
    data = [
        {"src": s, "mt": h, "ref": r}
        for s, h, r in zip(sources, hypotheses, references)
    ]
    output = model.predict(data, batch_size=batch_size, gpus=gpus)
    return {"system_score": output.system_score, "segment_scores": list(output.scores)}
