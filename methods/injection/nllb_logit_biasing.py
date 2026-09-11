"""NLLB-side logit-level glossary biasing -- the extension Ch.6 names as
unattempted future work: "Also boosting the translation stage ... is a
natural extension and is left as future work" (S6.4).

Motivation, dated 2026-09-01
------------------------------
Overnight run on whisper-small/base (2026-08-31->09-01): Whisper-side logit
biasing produces a real, significant ASR-side gain (+0.044 base, +0.021
small, both p<0.01, scored against the gold Spanish transcript) that shrinks
to non-significant by the time it reaches end-to-end grounded TermAcc against
the interpreter reference (+0.015 base p=0.30, +0.011 small p=0.32). The
correct Spanish term is reaching the translation stage more often, but
nothing then pushes NLLB to render it as the correct English term -- exactly
the gap this module targets.

Same mechanism as `methods/injection/logit_biasing.py`'s Whisper-side bias,
applied to NLLB's decoder instead: `SequenceBiasLogitsProcessor` favouring
the token sequences of each glossary term's own ENGLISH rendering (the
target-language form -- already available in `data/cache/term_translations_
es_en.json`, no new translation needed to build the bias list itself).

Deliberately new, parallel code rather than editing `methods/cascade/
nllb_mt.py`, following this repo's standing convention: other experiments'
results depend on that module's exact behaviour being unchanged.
"""

from __future__ import annotations

import re
from functools import lru_cache

MODEL_NAME = "facebook/nllb-200-3.3B"
SRC_LANG = "spa_Latn"
TGT_LANG = "eng_Latn"

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@lru_cache(maxsize=1)
def _load_model(device: str = "cuda"):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, src_lang=SRC_LANG)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16)
    model.to(device)
    model.eval()
    return tokenizer, model


def _build_sequence_bias(terms: list[str], weights: list[float], tokenizer) -> dict:
    """{token_id_tuple: bias_value}, over NLLB's own vocabulary.

    Both leading-space and no-leading-space variants (NLLB's BPE tokenizes
    "term" differently depending on sentence position, same reasoning as
    the Whisper-side module), and both a capitalized and lowercase variant,
    since an English glossary term's correct casing at translation time is
    not guaranteed to match the cached translation's casing exactly.
    """
    sequence_bias: dict[tuple[int, ...], float] = {}
    for term, weight in zip(terms, weights):
        variants = {term, f" {term}", term.capitalize(), f" {term.capitalize()}",
                   term.lower(), f" {term.lower()}"}
        for variant in variants:
            ids = tuple(tokenizer.encode(variant, add_special_tokens=False))
            if ids:
                sequence_bias[ids] = weight
    return sequence_bias


def translate_with_bias(
    text: str,
    terms: list[str],
    weights: list[float] | None = None,
    uniform_weight: float = 4.0,
    device: str = "cuda",
    beam_size: int = 5,
    max_new_tokens: int = 400,
) -> str:
    """Translate Spanish text into English with target-side terms biased.

    `terms` are the ENGLISH forms of the glossary (i.e. already translated),
    matching what should appear in the output -- this biases NLLB's decoder
    directly, not the Spanish source.
    """
    import torch
    from transformers import LogitsProcessorList, SequenceBiasLogitsProcessor

    tokenizer, model = _load_model(device=device)
    w = weights if weights is not None else [uniform_weight] * len(terms)
    sequence_bias = _build_sequence_bias(terms, w, tokenizer) if terms else {}

    generate_kwargs_base = {
        "forced_bos_token_id": tokenizer.convert_tokens_to_ids(TGT_LANG),
        "num_beams": beam_size, "max_new_tokens": max_new_tokens,
    }
    if sequence_bias:
        bias_list = [[list(ids), val] for ids, val in sequence_bias.items()]
        generate_kwargs_base["logits_processor"] = LogitsProcessorList(
            [SequenceBiasLogitsProcessor(sequence_bias=bias_list)]
        )

    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text.strip()) if s.strip()]
    if not sentences:
        return ""
    out = []
    for s in sentences:
        inputs = tokenizer(s, return_tensors="pt", truncation=True, max_length=1024).to(device)
        with torch.no_grad():
            gen = model.generate(**inputs, **generate_kwargs_base)
        out.append(tokenizer.batch_decode(gen, skip_special_tokens=True)[0].strip())
    return " ".join(out)


def translate_with_scoped_bias(
    sentences: list[str],
    per_sentence_terms: list[list[tuple[str, float]]],
    device: str = "cuda",
    beam_size: int = 5,
    max_new_tokens: int = 400,
) -> str:
    """Translate pre-split sentences, biasing each sentence ONLY toward the
    terms actually expected in it, not every candidate for the whole session.

    Root-cause fix for a real decode-collapse bug found 2026-09-01:
    `translate_with_bias` builds one sequence_bias dict from ALL terms and
    applies it, unchanged, to every sentence of a multi-sentence session --
    a term expected in sentence 3 still pushes sentences 1, 2, 4, 5... toward
    it, with nothing there to legitimately produce. Measured directly: this
    produces catastrophic repetition collapse (a single word repeated
    hundreds to tens of thousands of times) in 6-13% of sessions even at
    the "safe" weight=4.0 used throughout exp29/exp30, worse at higher
    weight (18/126 sessions collapsed testing a weight-8.0 variant).

    `per_sentence_terms[i]` is the list of (term, weight) pairs to bias for
    `sentences[i]`; empty for a sentence with no located candidate. Caller
    is responsible for localisation (e.g. exp30's `candidate_sentences`).
    """
    import torch
    from transformers import LogitsProcessorList, SequenceBiasLogitsProcessor

    tokenizer, model = _load_model(device=device)
    out = []
    for sent, term_weights in zip(sentences, per_sentence_terms):
        kwargs = {
            "forced_bos_token_id": tokenizer.convert_tokens_to_ids(TGT_LANG),
            "num_beams": beam_size, "max_new_tokens": max_new_tokens,
        }
        if term_weights:
            terms = [t for t, _ in term_weights]
            weights = [w for _, w in term_weights]
            bias = _build_sequence_bias(terms, weights, tokenizer)
            if bias:
                bias_list = [[list(ids), val] for ids, val in bias.items()]
                kwargs["logits_processor"] = LogitsProcessorList(
                    [SequenceBiasLogitsProcessor(sequence_bias=bias_list)]
                )
        inputs = tokenizer(sent, return_tensors="pt", truncation=True, max_length=1024).to(device)
        with torch.no_grad():
            gen = model.generate(**inputs, **kwargs)
        out.append(tokenizer.batch_decode(gen, skip_special_tokens=True)[0].strip())
    return " ".join(out)
