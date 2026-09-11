"""COMET-Kiwi (thesis Ch.3 S3.3.2, S3.4, S3.5): reference-free QE metric.

Scores system output against the source alone, never consulting the
interpreter reference. This is the metric this thesis treats as the most
honest single indicator of quality (Ch.3 S3.4): every reference-based
metric in the protocol (BLEU, chrF, COMET-DA) is measuring both translation
quality and how closely the output happens to resemble one interpreter's
paraphrase/compression choices on a given day, since EPIC references are
live interpreter output, not literal reference translations. COMET-Kiwi
sidesteps that conflation by construction.

COMET-Kiwi also drives Stage 2 ranking (`methods/ranking/comet_kiwi_delta.py`,
thesis Ch.6): each glossary candidate is ranked by the COMET-Kiwi delta it
produces when injected vs. not. Using the same metric for ranking and for
evaluation is deliberate (Ch.3 S3.5) — the ranking stage optimizes directly
for what this module reports, not a merely-correlated proxy.

Requires `unbabel-comet` and downloads `Unbabel/wmt22-cometkiwi-da` on
first use (gated on HuggingFace — requires `huggingface-cli login` with a
token that has accepted the model's license, since Unbabel gates this
checkpoint).
"""

from __future__ import annotations

from functools import lru_cache

from methods.eval.normalization import normalize_epic_transcript

_MODEL_NAME = "Unbabel/wmt22-cometkiwi-da"


@lru_cache(maxsize=1)
def _load_model():
    from comet import download_model, load_from_checkpoint

    checkpoint = download_model(_MODEL_NAME)
    return load_from_checkpoint(checkpoint)


def _predict_kwargs(gpus: int, device: str | None) -> dict:
    """Translate this repo's `--device cuda:N` convention into the specific
    `devices=[N]` COMET's underlying predict() needs.

    Real bug found and fixed 2026-08-24: every call site in this repo was
    passing only `gpus=1` (a COUNT, not a device index) -- PyTorch
    Lightning's Trainer(gpus=1) with no explicit device silently always
    selects physical GPU 0, regardless of which `cuda:N` string the rest
    of a script's pipeline was told to use. This is not a correctness bug
    (COMET-Kiwi produces identical scores regardless of which physical GPU
    computes them, so no previously-reported number in this repo is
    wrong), but it meant every COMET-Kiwi call across the whole codebase
    silently contended for GPU 0 no matter what `--device` was requested
    -- a real contributor to the GPU-0-specifically-always-contended
    pattern observed repeatedly this session. Now explicit.
    """
    if gpus == 0 or device is None or not device.startswith("cuda"):
        return {"gpus": gpus}
    index = int(device.split(":")[1]) if ":" in device else 0
    return {"gpus": 1, "devices": [index]}


def corpus_comet_kiwi(
    sources: list[str],
    hypotheses: list[str],
    normalize: bool = True,
    batch_size: int = 8,
    gpus: int = 1,
    device: str | None = None,
) -> dict:
    """Segment and corpus-level COMET-Kiwi scores. No reference used.

    Args:
        device: this repo's `"cuda:N"` device string, if known -- pins
            the underlying model to the correct physical GPU (see
            `_predict_kwargs`'s docstring for why this matters). Falls
            back to `gpus`-only behavior (always physical GPU 0) if
            omitted, for backward compatibility with older call sites
            not yet updated to pass it.

    Returns: dict with "system_score" (corpus-level) and "segment_scores"
        (one float per input pair, same order as `sources`/`hypotheses`).
    """
    if normalize:
        sources = [normalize_epic_transcript(s) for s in sources]
        hypotheses = [normalize_epic_transcript(h) for h in hypotheses]

    model = _load_model()
    data = [{"src": s, "mt": h} for s, h in zip(sources, hypotheses)]
    output = model.predict(data, batch_size=batch_size, **_predict_kwargs(gpus, device))
    return {"system_score": output.system_score, "segment_scores": list(output.scores)}


def per_term_comet_kiwi_delta(
    source: str,
    hypothesis_without_term: str,
    hypothesis_with_term: str,
    gpus: int = 1,
    device: str | None = None,
) -> float:
    """Single-term COMET-Kiwi delta: score(with term injected) - score(without).

    Thin convenience wrapper for `methods/ranking/comet_kiwi_delta.py`,
    which calls this once per candidate term per utterance (or an
    aggregated/batched variant of it — the exact at-scale procedure is
    still TBD, thesis Ch.6 S6.1.2, see `docs/plan.md`).

    Args: see `corpus_comet_kiwi`'s `device` docstring — same real
    GPU-pinning fix applies here.
    """
    model = _load_model()
    data = [
        {"src": source, "mt": hypothesis_without_term},
        {"src": source, "mt": hypothesis_with_term},
    ]
    output = model.predict(data, batch_size=2, **_predict_kwargs(gpus, device))
    without_score, with_score = output.scores
    return with_score - without_score
