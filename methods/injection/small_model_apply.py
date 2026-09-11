"""Prompt/logit injection on a SMALLER Whisper model (exp17), parameterized
by checkpoint size rather than hardcoded to whisper-large-v3.

Why this experiment exists
---------------------------
exp12/exp15/exp16 all converge on one finding: on Whisper large-v3,
baseline ASR is already correct on 92-99% of the terms this thesis's
discovery methods propose, so injection has very little room to help --
confirmed directly, the one condition with real headroom (TF-IDF's lower-
accuracy ~88% candidate population) was also the one condition with a
real, significant push effect. large-v3 (1.55B params) is a strong model;
most real-world / low-resource interpreting deployments cannot afford it.
This tests the natural hypothesis directly: does glossary injection help
MORE on a genuinely weaker model, where baseline errors are more common
to begin with?

Deliberately NOT touching `methods/injection/prompt_biasing.py` /
`logit_biasing.py` / `methods/cascade/whisper_asr.py` -- those hardcode
`openai/whisper-large-v3` and every other experiment tonight depends on
that being unchanged. This module is new, parallel code, parameterized by
checkpoint name, following this session's standing convention of adding
new code rather than editing shared files other results depend on.

Same 448-position decoder-budget handling as `methods/routing/moe_apply.py`
(prompt_ids share the budget with generated output) and the same "don't
slice the prompt off the output" fix (verified: this transformers version
already excludes the prompt from `generate()`'s returned sequence).
"""

from __future__ import annotations

from functools import lru_cache

MAX_TARGET_POSITIONS = 448
CHUNK_SEC = 30


@lru_cache(maxsize=4)
def _load_model(model_name: str, device: str = "cuda"):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name, dtype=torch.float16)
    model.to(device)
    model.eval()
    return processor, model


def _load_audio(audio_path: str, sample_rate: int = 16000):
    import librosa

    y, _sr = librosa.load(audio_path, sr=sample_rate, mono=True)
    return y


def transcribe_with_plan(
    audio_path: str,
    model_name: str,
    prompt_terms: list[str],
    logit_terms: list[str],
    logit_weights: list[float],
    device: str = "cuda",
    beam_size: int = 5,
    max_prompt_tokens: int = 128,
) -> str:
    """Same mechanism as moe_apply.transcribe_with_plan, parameterized by model_name."""
    import torch
    from transformers import LogitsProcessorList, SequenceBiasLogitsProcessor

    from methods.injection.logit_biasing import _build_sequence_bias
    from methods.injection.prompt_biasing import build_prompt

    processor, model = _load_model(model_name, device=device)
    tokenizer = processor.tokenizer
    audio = _load_audio(audio_path)

    sequence_bias = _build_sequence_bias(logit_terms, logit_weights, tokenizer) if logit_terms else {}

    prompt_ids = None
    if prompt_terms:
        prompt_text = build_prompt(prompt_terms, tokenizer, max_tokens=max_prompt_tokens)
        if prompt_text:
            prompt_ids = processor.get_prompt_ids(prompt_text, return_tensors="pt").to(device)

    chunk_len = CHUNK_SEC * 16000
    chunks = [audio[i:i + chunk_len] for i in range(0, len(audio), chunk_len)] or [audio]

    texts: list[str] = []
    for chunk in chunks:
        if len(chunk) == 0:
            continue
        inputs = processor(chunk, sampling_rate=16000, return_tensors="pt").to(device)
        inputs["input_features"] = inputs["input_features"].to(torch.float16)

        n_prompt = int(prompt_ids.shape[-1]) if prompt_ids is not None else 0
        max_new = max(64, min(440, MAX_TARGET_POSITIONS - n_prompt - 8))
        kwargs: dict = {"language": "es", "task": "transcribe", "num_beams": beam_size, "max_new_tokens": max_new}
        if sequence_bias:
            kwargs["logits_processor"] = LogitsProcessorList([
                SequenceBiasLogitsProcessor(sequence_bias=[[list(ids), val] for ids, val in sequence_bias.items()])
            ])
        if prompt_ids is not None:
            kwargs["prompt_ids"] = prompt_ids

        with torch.no_grad():
            out = model.generate(**inputs, **kwargs)
        texts.append(processor.decode(out[0], skip_special_tokens=True).strip())

    return " ".join(t for t in texts if t)
