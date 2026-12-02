"""SeamlessM4T v2 text-to-text MT with target-side glossary biasing (exp47).

Same mechanism as `nllb_logit_biasing.py`: a `SequenceBiasLogitsProcessor`
that adds a uniform weight to the token sequences of each glossary term's
English rendering (same case/space variants), applied to SeamlessM4T v2's
text decoder instead of NLLB's. Tests whether the MT-side bias transfers to
a second, newer translation model. New parallel code, following this repo's
convention of not editing modules that other results depend on.
"""

from __future__ import annotations

import re
from functools import lru_cache

MODEL_NAME = "facebook/seamless-m4t-v2-large"
SRC_LANG = "spa"
TGT_LANG = "eng"

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@lru_cache(maxsize=1)
def _load_model(device: str = "cuda"):
    import torch
    from transformers import AutoProcessor, SeamlessM4Tv2ForTextToText

    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model = SeamlessM4Tv2ForTextToText.from_pretrained(MODEL_NAME, dtype=torch.float16)
    model.to(device)
    model.eval()
    return processor, model


def _build_sequence_bias(terms: list[str], weights: list[float], tokenizer) -> dict:
    """{token_id_tuple: bias_value} over Seamless's own vocabulary."""
    sequence_bias: dict[tuple[int, ...], float] = {}
    for term, weight in zip(terms, weights):
        variants = {term, f" {term}", term.capitalize(), f" {term.capitalize()}",
                    term.lower(), f" {term.lower()}"}
        for variant in variants:
            ids = tuple(tokenizer.encode(variant, add_special_tokens=False))
            if ids:
                sequence_bias[ids] = weight
    return sequence_bias


def translate(
    text: str,
    terms: list[str] | tuple = (),
    uniform_weight: float = 2.0,
    device: str = "cuda",
    beam_size: int = 5,
    max_new_tokens: int = 400,
) -> str:
    """Spanish text in, English text out, sentence by sentence (as for NLLB).

    `terms` are the ENGLISH targets of the glossary; empty means no bias.
    """
    import torch
    from transformers import LogitsProcessorList, SequenceBiasLogitsProcessor

    processor, model = _load_model(device=device)
    kwargs = {"tgt_lang": TGT_LANG, "num_beams": beam_size, "max_new_tokens": max_new_tokens}
    if terms:
        bias = _build_sequence_bias(list(terms), [uniform_weight] * len(terms), processor.tokenizer)
        if bias:
            kwargs["logits_processor"] = LogitsProcessorList(
                [SequenceBiasLogitsProcessor(sequence_bias=[[list(ids), v] for ids, v in bias.items()])]
            )

    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text.strip()) if s.strip()]
    out = []
    for s in sentences:
        inputs = processor(text=s, src_lang=SRC_LANG, return_tensors="pt",
                           truncation=True, max_length=1024).to(device)
        with torch.no_grad():
            gen = model.generate(**inputs, **kwargs)
        out.append(processor.decode(gen[0].tolist(), skip_special_tokens=True).strip())
    return " ".join(out)
