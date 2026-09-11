"""Logit-level (contextual) glossary biasing (thesis Ch.6 S6.2.2).

Directly adjusts the output logits at each decoding step to favor tokens
belonging to glossary terms, without relying on the model's own prompt-
conditioning behavior.

Backend note: the thesis names two equivalent implementations — CTranslate2's
`sequence_bias` mechanism (from an unmerged PR, `ctranslate2_pr1789`) and,
"where the HuggingFace Transformers implementation of the pipeline is used
instead," `transformers.SequenceBiasLogitsProcessor` (Ch.6 S6.2.2). The
CTranslate2 `sequence_bias` parameter is confirmed NOT present in the
installed, released `ctranslate2` package (checked directly against
`Whisper.generate()`'s signature) — using it would require applying the
unmerged PR as a source patch. This module uses the `transformers` path
instead, on the same `openai/whisper-large-v3` checkpoint already used by
SUGD (`methods/discovery/sugd/sugd.py`), which keeps the biasing pass
self-contained without patching a third-party C++ library mid-thesis.
"""

from __future__ import annotations

from functools import lru_cache

MODEL_NAME = "openai/whisper-large-v3"
CHUNK_SEC = 30  # Whisper's fixed native input window


@lru_cache(maxsize=1)
def _load_model(device: str = "cuda"):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(MODEL_NAME)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME, dtype=torch.float16)
    model.to(device)
    model.eval()
    return processor, model


def _load_audio(audio_path: str, sample_rate: int = 16000):
    import librosa

    y, _sr = librosa.load(audio_path, sr=sample_rate, mono=True)
    return y


def _build_sequence_bias(terms: list[str], weights: list[float], tokenizer) -> dict:
    """{token_id_tuple: bias_value}, keyed on tokenizer-specific token IDs.

    Each term contributes a bias to every one of its own token sequences;
    a term tokenizing to multiple BPE pieces gets its full sequence biased
    together, not just its first token, so multi-token domain terms
    (the common case for institutional/technical vocabulary) are biased
    as a unit.
    """
    sequence_bias: dict[tuple[int, ...], float] = {}
    for term, weight in zip(terms, weights):
        # Both leading-space and no-leading-space variants, since Whisper's
        # BPE tokenizes "word" differently depending on what precedes it.
        for variant in (term, f" {term}"):
            ids = tuple(tokenizer.encode(variant, add_special_tokens=False))
            if ids:
                sequence_bias[ids] = weight
    return sequence_bias


def _transcribe_chunk_with_bias(chunk, sequence_bias: dict, processor, model, device: str, beam_size: int) -> str:
    import torch
    from transformers import LogitsProcessorList, SequenceBiasLogitsProcessor

    inputs = processor(chunk, sampling_rate=16000, return_tensors="pt").to(device)
    inputs["input_features"] = inputs["input_features"].to(torch.float16)

    generate_kwargs = {"language": "es", "task": "transcribe", "num_beams": beam_size, "max_new_tokens": 440}
    if sequence_bias:
        bias_list = [[list(ids), val] for ids, val in sequence_bias.items()]
        generate_kwargs["logits_processor"] = LogitsProcessorList(
            [SequenceBiasLogitsProcessor(sequence_bias=bias_list)]
        )

    with torch.no_grad():
        out = model.generate(**inputs, **generate_kwargs)
    return processor.batch_decode(out, skip_special_tokens=True)[0].strip()


def transcribe_with_bias(
    audio_path: str,
    terms: list[str],
    weights: list[float] | None = None,
    uniform_weight: float = 4.0,
    device: str = "cuda",
    beam_size: int = 5,
) -> str:
    """Transcribe with glossary terms biased at the logit level.

    Args:
        terms: glossary terms to bias toward.
        weights: per-term bias strength; if omitted, every term gets
            `uniform_weight` (the "logit-only, fixed, uniform weight"
            condition in thesis Ch.7 Table 7.4). Per-term scaled weights
            (the dynamic policy's `beta * S_i`) are supplied by
            `dynamic_policy.py`, not computed here.

    Chunked to Whisper's 30s window — a plain single `generate()` call on
    longer audio silently truncates (verified directly building
    `experiments/exp_finetune_baseline/run.py`: corpus BLEU/chrF collapsed
    to near-zero with no error, only visible via hypothesis/reference
    length ratio). Same fix as that module and the SeamlessM4T long-audio
    fix (`methods/seamlessm4t/seamless_m4t.py`).
    """
    processor, model = _load_model(device=device)
    audio = _load_audio(audio_path)

    w = weights if weights is not None else [uniform_weight] * len(terms)
    sequence_bias = _build_sequence_bias(terms, w, processor.tokenizer)

    chunk_len = CHUNK_SEC * 16000
    chunks = [audio[i:i + chunk_len] for i in range(0, len(audio), chunk_len)] or [audio]
    texts = [
        _transcribe_chunk_with_bias(c, sequence_bias, processor, model, device, beam_size)
        for c in chunks if len(c) > 0
    ]
    return " ".join(texts)
