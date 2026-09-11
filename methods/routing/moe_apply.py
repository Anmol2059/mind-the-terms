"""Apply a routed MoE injection plan in a single decode (exp11).

Why this exists instead of reusing `dynamic_policy.apply_injection`
--------------------------------------------------------------------
`methods/injection/dynamic_policy.apply_injection` handles a mixed plan by
folding the prompt-tier terms INTO the logit-biased call at a low fixed
weight (0.25x the smallest logit weight), because the two mechanisms live
behind different Whisper entry points in this repo and merging two
separate decodes token-by-token is not a well-defined operation. That is a
reasonable engineering choice for the dynamic policy, but it breaks a
property exp11 specifically needs: **the deployed action must be the same
action the label was measured under.**

exp11's Stage A measures `delta_prompt` by actually setting Whisper's
`initial_prompt`. If a term the gate routes to PROMPT is then deployed as
a weak logit bias, the gate has been trained on one intervention and
evaluated on a different one, and the resulting number means nothing. So
this module applies both mechanisms in ONE decode: `prompt_ids` carries
the prompt-tier terms while `SequenceBiasLogitsProcessor` carries the
logit-tier terms, exactly as each was measured.

`methods/injection/dynamic_policy.py` and `methods/injection/logit_biasing.py`
are deliberately left untouched -- every existing thesis result depends on
their current behaviour, and changing them would silently invalidate
already-published numbers.

Whisper's 448-position decoder budget
--------------------------------------
`prompt_ids` are *decoder* inputs, so they consume the same 448-position
budget as the transcription itself. The repo's usual
`max_new_tokens=440` therefore crashes outright the moment any prompt is
attached (found by smoke test: a 20-token prompt gives 20+440=460 > 448,
raising a hard ValueError, not a silent truncation). `max_new_tokens` is
computed per call from the actual prompt length instead of assumed, and
`max_prompt_tokens` defaults to 128 rather than Whisper's nominal 224 cap
so that a long glossary can never crowd out the transcription of a full
30-second chunk. Unprompted calls keep the full 440.

Chunking
--------
Same 30-second chunk-and-concatenate as everywhere else in this repo: a
plain `generate()` on longer audio silently truncates to Whisper's native
window with no error. The prompt is re-applied to every chunk, which is
the intended semantics -- each chunk is decoded as its own utterance and
each should see the glossary.
"""

from __future__ import annotations

MAX_TARGET_POSITIONS = 448  # Whisper's decoder position budget (prompt + output)


def transcribe_with_plan(
    audio_path: str,
    prompt_terms: list[str],
    logit_terms: list[str],
    logit_weights: list[float],
    device: str = "cuda",
    beam_size: int = 5,
    max_prompt_tokens: int = 128,
) -> str:
    """One decode applying prompt-biasing and logit-biasing simultaneously."""
    import torch
    from transformers import LogitsProcessorList, SequenceBiasLogitsProcessor

    from methods.injection.logit_biasing import (
        CHUNK_SEC, _build_sequence_bias, _load_audio, _load_model,
    )
    from methods.injection.prompt_biasing import build_prompt

    processor, model = _load_model(device=device)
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

        # Reserve room for the decoder prompt plus Whisper's 4 forced
        # special tokens inside the 448-position decoder budget.
        n_prompt = int(prompt_ids.shape[-1]) if prompt_ids is not None else 0
        max_new = max(64, min(440, MAX_TARGET_POSITIONS - n_prompt - 8))
        kwargs: dict = {"language": "es", "task": "transcribe",
                        "num_beams": beam_size, "max_new_tokens": max_new}
        if sequence_bias:
            kwargs["logits_processor"] = LogitsProcessorList([
                SequenceBiasLogitsProcessor(
                    sequence_bias=[[list(ids), val] for ids, val in sequence_bias.items()]
                )
            ])
        if prompt_ids is not None:
            kwargs["prompt_ids"] = prompt_ids

        with torch.no_grad():
            out = model.generate(**inputs, **kwargs)
        # Do NOT slice the prompt off the output. Verified directly against
        # this installed transformers version (4.57.x): `generate(prompt_ids=...)`
        # already excludes the prompt from the returned sequence -- with a
        # 16-token prompt, `out[0]` began at the first *transcript* token, not
        # at the prompt's `<|startofprev|>`. An earlier version of this
        # function defensively dropped `len(prompt_ids)` leading tokens, which
        # silently deleted the first N words of every prompted transcript
        # (caught by smoke test: "El acta de la sesion de ayer ha sido
        # distribuida y debo..." came back as "debo...", losing more text the
        # longer the prompt). Left unfixed, that would have corrupted every
        # measured `delta_prompt` label rather than raising an error.
        texts.append(processor.decode(out[0], skip_special_tokens=True).strip())

    return " ".join(t for t in texts if t)
