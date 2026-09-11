"""Round-trip consistency: a discovery signal for the failure mode SUGD
cannot detect (thesis Ch.5/Ch.7, exp09 -- not one of the 5 planned
experiments, added 2026-08-27 directly from advisor feedback).

SUGD's two signals (token entropy, multi-sample decoding disagreement)
both measure Whisper's uncertainty about itself: how spread its own
probability mass is, or how much it disagrees with itself across
resampled decodes. Both structurally cannot detect a model being
*confidently wrong* -- if the model commits to one incorrect word with a
sharply peaked distribution, entropy stays low and resampling keeps
returning the same wrong answer, so neither signal ever fires. This
is a real, distinct failure mode from the cold-start limitation
(Ch.5 S5.2.3): cold-start is about a term never having been decoded
before; this is about a term being decoded, wrongly, with total
confidence.

Round-trip consistency catches a different signature of the same
underlying problem. Translate the Spanish ASR transcript to English
(the pipeline does this anyway), then translate that English back to
Spanish, and compare against the *original* Spanish transcript. A word
that survives this round trip intact was probably transcribed and
translated coherently. A word that does not survive -- vanishes,
changes, or gets replaced by something semantically adjacent -- is a
candidate for exactly the "confidently wrong" case SUGD cannot see,
because the round trip probes translation *consistency*, not decoding
*uncertainty*; a model can be maximally confident and still produce
output that doesn't round-trip cleanly.

Entirely training-free: reuses the same frozen NLLB checkpoint already
loaded for the forward translation, just with a second, non-mutating
tokenizer instance for the reverse direction (see
`methods/cascade/nllb_mt.translate_back_to_spanish`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

# Shares SUGD's stopword list by import rather than duplicating it --
# same purpose (keep function words out of the candidate list).
from methods.discovery.sugd.sugd import _STOPWORDS


@dataclass
class RoundtripCandidate:
    word: str
    score: float


def _normalize(word: str) -> str:
    return re.sub(r"[^\wáéíóúñÁÉÍÓÚÑüÜ]", "", word).lower()


def discover_from_texts(
    original_transcript: str,
    back_translated_transcript: str,
    top_n: int = 20,
) -> list[RoundtripCandidate]:
    """Pure text function (no model calls) -- the actual round-trip
    translation happens in the caller, via
    `methods.cascade.nllb_mt.translate` (forward) and
    `translate_back_to_spanish` (reverse). Kept separate from model
    inference so this alignment logic can be tested/reused without
    needing a GPU.

    Candidates are original-transcript words that do not survive the
    round trip, ranked by word length descending (a simple, defensible
    heuristic: short mismatches are disproportionately determiners,
    prepositions, and conjugation artifacts that shift harmlessly under
    translation, while longer mismatches are more likely genuine content
    words -- names, technical terms -- whose round-trip failure reflects
    a real translation problem rather than function-word noise).
    """
    original_words = original_transcript.split()
    back_words = back_translated_transcript.split()

    original_norm = [_normalize(w) for w in original_words]
    back_norm = {_normalize(w) for w in back_words if _normalize(w)}

    matcher = SequenceMatcher(a=original_norm, b=[_normalize(w) for w in back_words], autojunk=False)
    matched_indices: set[int] = set()
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            matched_indices.update(range(i1, i2))

    candidates: dict[str, int] = {}
    for i, (word, norm) in enumerate(zip(original_words, original_norm)):
        if not norm or len(norm) < 3 or norm in _STOPWORDS:
            continue
        if i in matched_indices:
            continue
        # Also excuse it if the exact normalized word appears ANYWHERE in
        # the back-translation (even out of aligned position) -- word
        # order legitimately shifts under translation, and the point is
        # semantic survival, not positional survival.
        if norm in back_norm:
            continue
        candidates[norm] = max(candidates.get(norm, 0), len(norm))

    ranked = sorted(candidates.items(), key=lambda kv: kv[1], reverse=True)
    return [RoundtripCandidate(word=w, score=float(length)) for w, length in ranked[:top_n]]


def discover(
    source_text: str,
    mt_output: str,
    device: str = "cuda",
    top_n: int = 20,
) -> list[RoundtripCandidate]:
    """Full pipeline: back-translate `mt_output` (already-computed English
    translation of `source_text`) to Spanish, then flag original-transcript
    words that don't survive the round trip.

    `source_text` and `mt_output` are both already available from the
    existing pipeline (baseline ASR transcript + its translation) --
    this function only adds the reverse translation, not a full second
    forward pass.
    """
    from methods.cascade.nllb_mt import translate_back_to_spanish

    back_translated = translate_back_to_spanish(mt_output, device=device)
    return discover_from_texts(source_text, back_translated, top_n=top_n)
