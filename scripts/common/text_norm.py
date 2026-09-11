"""Canonical text normalisation, shared by every experiment arm.

Every WER / CER / TermAcc number in this repo goes through the functions here.
That is deliberate: normalising differently in different arms silently changes
the metric, and a 1-2 point WER "improvement" can be pure normalisation
artefact. If a normalisation rule needs to change, it changes here once and
every arm is re-run — never per-arm.

Two levels are provided, because they answer different questions:

- `normalize_for_wer` is aggressive (case, punctuation, number words folded
  away). It answers "did the model get the words right".
- `normalize_for_term` is conservative: it keeps intra-word characters that
  distinguish domain terms from each other, because EU jargon leans on
  acronyms and hyphenated compounds ("EU-wide", "co-decision") that the
  aggressive normaliser would smear together.
"""

from __future__ import annotations

import re
import unicodedata

# Spelled-out numbers are folded to digits so that "twenty twenty" and "2020"
# do not count as errors against each other. VoxPopuli references come from
# edited proceedings and are inconsistent about this; Whisper is also
# inconsistent. Folding removes a systematic bias that has nothing to do with
# the biasing methods under test.
_UNITS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90",
}

# Contractions and orthographic variants seen in EP proceedings vs Whisper
# output. Expanded on both sides so the choice never costs an error.
_CONTRACTIONS = {
    "can't": "cannot", "won't": "will not", "n't": " not",
    "'re": " are", "'ve": " have", "'ll": " will", "'m": " am",
    "'d": " would",
}

_APOSTROPHES = dict.fromkeys(map(ord, "‘’ʼ′`"), "'")
_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―"), "-")


def _base_clean(text: str) -> str:
    """Unicode, quote and dash canonicalisation common to both levels."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_APOSTROPHES).translate(_DASHES)
    return text.strip()


def normalize_for_wer(text: str) -> str:
    """Aggressive normalisation for WER / CER scoring.

    Lowercases, expands contractions, folds number words to digits, strips all
    punctuation, and collapses whitespace. Hyphens become spaces here (so
    "EU-wide" scores as two tokens) because WER is a word-level metric and
    splitting is the convention ASR literature uses.
    """
    text = _base_clean(text).lower()

    for src, dst in _CONTRACTIONS.items():
        text = text.replace(src, dst)

    # Hyphens and slashes to spaces before punctuation stripping, so compounds
    # split into words rather than fusing ("EU-wide" -> "eu wide", not "euwide").
    text = re.sub(r"[-/]", " ", text)
    text = re.sub(r"[^\w\s']", " ", text)
    text = text.replace("'", "")

    tokens = [_UNITS.get(tok, tok) for tok in text.split()]
    return " ".join(tokens)


def normalize_for_term(text: str) -> str:
    """Conservative normalisation for domain-term matching.

    Lowercases and drops sentence punctuation, but *keeps* internal hyphens so
    that multi-part domain terms stay distinguishable. Number words are NOT
    folded, because directive and regulation references are matched as written.
    """
    text = _base_clean(text).lower()
    text = re.sub(r"[^\w\s\-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokens_for_wer(text: str) -> list[str]:
    """Token list under WER normalisation. Convenience for metric code."""
    return normalize_for_wer(text).split()


def tokens_for_term(text: str) -> list[str]:
    """Token list under term normalisation. Convenience for glossary matching."""
    return normalize_for_term(text).split()
