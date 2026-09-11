"""NLLB-200-3.3B MT stage of the cascade (thesis Ch.4 S4.1.2).

Translates the Spanish transcript produced by `whisper_asr.py` into
English. No fine-tuning; used as released, same checkpoint/scale as the
MLLP-VRAIN UPV system and DuTerm cited in the thesis (Ch.4 S4.1.2) as
direct points of comparison.

Sentence-splitting, and why it's here
--------------------------------------
Verified against real EPIC ASR output: translating a multi-sentence
Spanish passage in one `generate()` call routinely drops later sentences
entirely (beam search settles on an early EOS after the first sentence,
same behavior at default settings and at num_beams=5). Confirmed on a real
example: "El acta ... observación. El señor Rubic tiene la palabra." (two
sentences) translated to only the first sentence, silently, no error, no
truncation warning. Forcing `min_new_tokens` "fixes" this case but
induces the opposite failure on other inputs — the model runs out of real
content to translate and hallucinates unrelated fluent text (verified: a
3-sentence input decoded into a fabricated, unrelated-looking parliamentary
remark). Translating sentence-by-sentence and joining the outputs avoids
both failure modes, at the cost of losing any genuine cross-sentence
context NLLB might have used (acceptable here — EPIC utterances are short
enough, and 3.3B-scale NLLB's cross-sentence context usage is limited
anyway).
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


def _translate_single(
    text: str,
    tokenizer,
    model,
    device: str,
    beam_size: int,
    max_new_tokens: int,
) -> str:
    import torch

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(device)
    forced_bos_token_id = tokenizer.convert_tokens_to_ids(TGT_LANG)

    with torch.no_grad():
        generated = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            num_beams=beam_size,
            max_new_tokens=max_new_tokens,
        )
    return tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()


def translate(
    text: str,
    device: str = "cuda",
    beam_size: int = 5,
    max_new_tokens: int = 400,
) -> str:
    """Translate Spanish text into English. No fine-tuning, no biasing.

    Splits on sentence boundaries and translates each sentence separately
    (see module docstring for why) — a no-op for single-sentence input.
    """
    tokenizer, model = _load_model(device=device)
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text.strip()) if s.strip()]
    if not sentences:
        return ""
    translated = [
        _translate_single(s, tokenizer, model, device, beam_size, max_new_tokens)
        for s in sentences
    ]
    return " ".join(translated)


@lru_cache(maxsize=1)
def _load_reverse_tokenizer():
    """English-as-source tokenizer for exp09's round-trip consistency check.

    Reuses `_load_model`'s already-loaded model weights (NLLB is the same
    checkpoint regardless of direction) rather than loading a second copy
    of the model — only the tokenizer's `src_lang` differs. Kept as a
    genuinely separate cached instance so this never mutates the primary
    tokenizer every other call site in this thesis assumes is fixed at
    `src_lang=spa_Latn`.
    """
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL_NAME, src_lang=TGT_LANG)


def translate_back_to_spanish(
    text: str,
    device: str = "cuda",
    beam_size: int = 5,
    max_new_tokens: int = 400,
) -> str:
    """Translate English text back into Spanish — exp09 round-trip
    consistency only, not used by any other experiment in this thesis.
    """
    import torch

    _, model = _load_model(device=device)
    reverse_tokenizer = _load_reverse_tokenizer()
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text.strip()) if s.strip()]
    if not sentences:
        return ""

    translated = []
    for s in sentences:
        inputs = reverse_tokenizer(s, return_tensors="pt", truncation=True, max_length=1024).to(device)
        forced_bos_token_id = reverse_tokenizer.convert_tokens_to_ids(SRC_LANG)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                forced_bos_token_id=forced_bos_token_id,
                num_beams=beam_size,
                max_new_tokens=max_new_tokens,
            )
        translated.append(reverse_tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip())
    return " ".join(translated)
