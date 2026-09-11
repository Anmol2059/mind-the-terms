"""Round-trip consistency: a signal for *confidently wrong* transcriptions.

The blind spot this exists to cover
------------------------------------
SUGD (Ch.5) scores a word by Whisper's decoding entropy and by
disagreement across temperature-sampled re-decodes. Both signals are
*uncertainty* signals, and both go quiet in exactly the case that hurts
most: when Whisper is fully committed to a wrong answer. A confidently
mis-transcribed proper name has low entropy and near-zero sample
disagreement, so SUGD structurally cannot flag it. This was verified
directly in this thesis against the Bradbourn/Bradburn worked example
(Ch.6): SUGD's catch there worked only because the model was *not* fully
confident.

Round-trip consistency attacks that blind spot from a different direction
entirely. Translate the ASR transcript ES->EN with NLLB, then translate
the result back EN->ES with the same frozen NLLB, and align the
back-translation against the original transcript word by word. A word
that survives a full semantic round trip intact was almost certainly
represented coherently; a word that does not survive it is one the MT
stage could not carry -- which is what a mis-transcribed or out-of-
vocabulary token looks like from downstream. Crucially this needs no
confidence signal from Whisper at all, so a confidently-wrong word is
just as detectable as an uncertain one.

Cost and scope
--------------
Uses the already-loaded, still-frozen NLLB (`methods/cascade/nllb_mt.py`)
for both directions -- no new model, no fine-tuning, no extra GPU
residency. The forward ES->EN pass is the cascade's own MT output and is
reused where the caller already has it, so the marginal cost of this
signal is one EN->ES decode per session.

What this is NOT
----------------
Round-trip / back-translation agreement as a quality-estimation heuristic
for MT is a long-standing, widely-used idea and is not claimed as novel
here. Its use in this thesis is narrow and specific: as one *routing
feature* among several, feeding a gate that decides how forcefully to
inject an already-discovered glossary term. Alignment uses the same
word-level `difflib.SequenceMatcher` convention SUGD already uses
internally (`methods/discovery/sugd/sugd.py::_disagreement_rates`), so
the two signals are directly comparable per word.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

_WORD = re.compile(r"\w+", re.UNICODE)

BACK_SRC_LANG = "eng_Latn"
BACK_TGT_LANG = "spa_Latn"


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.casefold())
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def _tokens(text: str) -> list[str]:
    return [_norm(m.group()) for m in _WORD.finditer(text)]


@dataclass
class RoundTripResult:
    back_translation: str
    survived: list[bool]          # per original-transcript token
    tokens: list[str]             # normalized original tokens
    global_ratio: float           # difflib similarity of the whole round trip


def back_translate(english_text: str, device: str = "cuda", beam_size: int = 5) -> str:
    """EN -> ES with the same frozen NLLB used forward.

    Loads its own English-source tokenizer (the cascade's cached tokenizer
    is pinned to src_lang=spa_Latn) but reuses the cached MODEL weights via
    `nllb_mt._load_model`, so this adds a tokenizer, not 6.6GB of GPU.
    Sentence-splits for the same reason the forward direction does -- see
    `methods/cascade/nllb_mt.py`'s module docstring on NLLB silently
    dropping later sentences of a multi-sentence input.
    """
    import torch

    from methods.cascade.nllb_mt import MODEL_NAME, _SENTENCE_SPLIT, _load_model  # noqa: PLC0415

    _, model = _load_model(device=device)
    tok = _back_tokenizer(MODEL_NAME)

    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(english_text.strip()) if s.strip()]
    if not sentences:
        return ""
    forced = tok.convert_tokens_to_ids(BACK_TGT_LANG)
    out = []
    for s in sentences:
        inputs = tok(s, return_tensors="pt", truncation=True, max_length=1024).to(device)
        with torch.no_grad():
            gen = model.generate(**inputs, forced_bos_token_id=forced,
                                 num_beams=beam_size, max_new_tokens=400)
        out.append(tok.batch_decode(gen, skip_special_tokens=True)[0].strip())
    return " ".join(out)


_BACK_TOK = {}


def _back_tokenizer(model_name: str):
    if model_name not in _BACK_TOK:
        from transformers import AutoTokenizer
        _BACK_TOK[model_name] = AutoTokenizer.from_pretrained(model_name, src_lang=BACK_SRC_LANG)
    return _BACK_TOK[model_name]


def roundtrip(
    spanish_transcript: str, english_translation: str, device: str = "cuda",
) -> RoundTripResult:
    """Round-trip the transcript and mark which original words survived.

    Args:
        spanish_transcript: the ASR output being checked.
        english_translation: its forward MT output -- passed in rather than
            recomputed, since every caller in this repo already has it from
            the baseline run, making the marginal cost one decode not two.
    """
    back = back_translate(english_translation, device=device)
    orig_toks = _tokens(spanish_transcript)
    back_toks = _tokens(back)

    matcher = SequenceMatcher(a=orig_toks, b=back_toks, autojunk=False)
    survived = [False] * len(orig_toks)
    for tag, i1, i2, _j1, _j2 in matcher.get_opcodes():
        if tag == "equal":
            for i in range(i1, i2):
                survived[i] = True
    return RoundTripResult(
        back_translation=back, survived=survived, tokens=orig_toks,
        global_ratio=matcher.ratio(),
    )


def term_divergence(term: str, rt: RoundTripResult) -> float:
    """Fraction of `term`'s occurrences that did NOT survive the round trip.

    1.0 = the term never survived (strong "confidently wrong" suspicion);
    0.0 = it always survived.

    A term that does not appear in the transcript at all returns 0.0, not
    1.0: an LLM-proposed term the speaker never actually said has nothing
    to be inconsistent about, and scoring it 1.0 would let a purely
    hallucinated candidate masquerade as the strongest possible evidence
    of a transcription error. Callers that need to distinguish "survived"
    from "absent" should check `term_support` as well.
    """
    hits = _term_positions(term, rt.tokens)
    if not hits:
        return 0.0
    return sum(1.0 for i in hits if not rt.survived[i]) / len(hits)


def term_support(term: str, rt: RoundTripResult) -> int:
    """How many times `term` occurs in the transcript (0 = not grounded in audio)."""
    return len(_term_positions(term, rt.tokens))


def _term_positions(term: str, tokens: list[str]) -> list[int]:
    parts = _tokens(term)
    if not parts:
        return []
    if len(parts) == 1:
        return [i for i, t in enumerate(tokens) if t == parts[0]]
    n = len(parts)
    return [i for i in range(len(tokens) - n + 1) if tokens[i:i + n] == parts]
