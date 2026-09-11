"""TF-IDF-based discovery (thesis Ch.5 S5.3).

Classical, frequency-based baseline: candidate terms are surfaced from a
session's own ASR transcript by how unusually often they occur relative to
a background corpus. Requires no audio-level signal — operates purely on
transcript text, which is what makes it independent of Whisper's own
uncertainty behavior (SUGD's signal) and a useful counterweight to it: the
two methods fail on different terms rather than the same ones.

Background corpus: the other sessions' transcripts in the eval subset
serve as the background (leave-one-out — the target session's own text is
excluded from its own background so it isn't scored against itself).
This is a reasonable default for EPIC (same register/domain throughout,
so "unusual relative to other EP speeches" is a meaningful signal) but
does mean TF-IDF scores are corpus-relative, not absolute; a genuinely
out-of-corpus domain term would need a different background.
"""

from __future__ import annotations

import re

from sklearn.feature_extraction.text import TfidfVectorizer

_TOKEN_PATTERN = r"(?u)\b[a-zA-ZáéíóúñÁÉÍÓÚÑüÜ]{3,}\b"  # drop 1-2 letter tokens, keep Spanish diacritics

# Shares the discovery-stage stopword list with SUGD (methods/discovery/sugd/sugd.py)
# so a function word doesn't count as a "distinctive" term just because sklearn's
# length filter alone doesn't catch 3+ letter stopwords like "que" or "los".
_STOPWORDS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al",
    "que", "en", "por", "para", "con", "sin", "es", "son",
    "se", "su", "sus", "lo", "le", "les", "esta", "este", "esto", "estas",
    "estos", "no", "si", "más", "pero", "como", "muy", "también", "ya",
}


def extract_candidates(
    target_text: str,
    background_texts: list[str],
    top_n: int = 20,
    ngram_range: tuple[int, int] = (1, 2),
) -> list[tuple[str, float]]:
    """Rank candidate terms in `target_text` by TF-IDF against `background_texts`.

    Returns a list of (term, score) sorted by descending score, length
    `top_n` (or fewer if the vocabulary is smaller).
    """
    documents = background_texts + [target_text]
    vectorizer = TfidfVectorizer(
        token_pattern=_TOKEN_PATTERN,
        ngram_range=ngram_range,
        lowercase=True,
        sublinear_tf=True,  # dampens raw frequency, closer to the "unusually often" framing
    )
    matrix = vectorizer.fit_transform(documents)
    target_row = matrix[-1].toarray().ravel()
    vocab = vectorizer.get_feature_names_out()

    scored = [
        (term, float(score))
        for term, score in zip(vocab, target_row)
        if score > 0 and not any(w in _STOPWORDS for w in term.split())
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_n]
