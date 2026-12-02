"""SUGD: Self-Uncertainty Glossary Discovery (thesis Ch.5 S5.2).

This thesis's own discovery method. Reads Whisper's own decoding behavior
— no gold transcript, no additional trained component — combining two
signals per word: token-level decoder entropy (S5.2.1) and multi-sample
decoding disagreement (S5.2.2).

Concrete parameters answering the thesis's own open TODOs
------------------------------------------------------------
Ch.5 S5.2.2 leaves the sample count, temperature, alignment method, and
combination rule as open decisions. Fixed here, documented so they can be
revisited:

- **5 samples**, temperature **0.7** for the disagreement pass (in
  addition to 1 greedy/deterministic pass for the entropy signal). 5 is a
  standard small-N choice in self-consistency literature (enough to
  reveal disagreement without redecoding the same audio a costly number
  of times); 0.7 is a moderate temperature — high enough to surface real
  alternative hypotheses, low enough that the samples stay linguistically
  plausible rather than degenerating into noise.
- **Alignment**: word-level, via `difflib.SequenceMatcher` between each
  sampled transcript's word list and the greedy transcript's word list.
  This is an approximation, not a full DTW/edit-distance alignment against
  audio timing — acceptable at EPIC's utterance lengths (seconds to a few
  minutes), where transcripts rarely diverge enough in length for
  index-based alignment to drift badly, but would need revisiting for much
  longer or noisier audio.
- **Combination rule**: per word, min-max normalize entropy and
  disagreement rate separately across the utterance, then take a flat
  0.5/0.5 average. A flat average is the simplest defensible default
  given no evidence yet (Chapter 7 exp02 has not run) that one signal
  should dominate; revisit once discovery-fusion results exist.

Backend note: uses `transformers` WhisperForConditionalGeneration rather
than `faster-whisper`/CTranslate2, because SUGD needs the full softmax
distribution at each decoding step for entropy, which CTranslate2's
public API does not expose. This is a discovery-time-only analysis pass —
the actual injected biasing later runs through the CTranslate2 pipeline
(`methods/cascade/`, `methods/injection/`) as in the rest of this thesis.

Chunked to Whisper's 30s window — a plain single `generate()` call on
longer audio silently truncates (same bug found and fixed in
`methods/seamlessm4t/seamless_m4t.py`, `methods/injection/logit_biasing.py`,
and `experiments/exp_finetune_baseline/run.py`). Each 30s chunk is decoded
(greedy + samples) independently, so entropy/disagreement are computed
within a chunk's own words, then concatenated across chunks in order
before the final global min-max normalization.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache

MODEL_NAME = "openai/whisper-large-v3"
N_SAMPLES = 5
SAMPLE_TEMPERATURE = 0.7
CHUNK_SEC = 30  # Whisper's fixed native input window

# Minimal Spanish stopword list — enough to keep function words out of the
# candidate glossary without pulling in a full external stopword resource.
_STOPWORDS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al",
    "y", "o", "que", "en", "a", "por", "para", "con", "sin", "es", "son",
    "se", "su", "sus", "lo", "le", "les", "esta", "este", "esto", "estas",
    "estos", "no", "si", "más", "pero", "como", "muy", "también", "ya",
}

# English equivalent, added for exp06 (running SUGD on the interpreter's
# English audio directly rather than the Spanish source) -- same purpose,
# keep function words out of the candidate list, not a full stopword corpus.
_STOPWORDS_EN = {
    "the", "a", "an", "of", "to", "and", "or", "that", "in", "on", "for",
    "with", "is", "are", "was", "were", "be", "been", "this", "these",
    "those", "not", "but", "as", "very", "also", "already", "it", "its",
    "he", "she", "they", "we", "you", "i", "at", "by", "from", "so", "if",
}

_STOPWORDS_BY_LANG = {"es": _STOPWORDS, "en": _STOPWORDS_EN}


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


def _group_tokens_into_words(
    token_ids: list[int],
    token_strs: list[str],
    token_entropies: list[float],
    tokenizer,
) -> list[tuple[str, float]]:
    """Group BPE tokens into words using Whisper's 'Ġ' word-start marker.

    Byte-level BPE tokens must be decoded together via the tokenizer, not
    string-concatenated: a single UTF-8 multi-byte character (e.g. 'ñ')
    can span a token boundary, and naively joining token *strings* produces
    mojibake (verified: "señor" -> "seãor" before this fix). Word
    boundaries are decided from the token strings' 'Ġ' marker; the word's
    actual text comes from `tokenizer.decode` on that word's token-ID span.

    Returns (word, mean_entropy_over_its_tokens) pairs, in order.
    """
    words: list[tuple[str, float]] = []
    current_ids: list[int] = []
    current_entropies: list[float] = []

    for tid, tok, ent in zip(token_ids, token_strs, token_entropies):
        if tok.startswith("<|"):  # special tokens (timestamps, language, etc.)
            continue
        starts_word = tok.startswith("Ġ") or not current_ids
        if starts_word and current_ids:
            text = tokenizer.decode(current_ids, skip_special_tokens=True).strip()
            words.append((text, sum(current_entropies) / len(current_entropies)))
            current_ids, current_entropies = [], []
        current_ids.append(tid)
        current_entropies.append(ent)

    if current_ids:
        text = tokenizer.decode(current_ids, skip_special_tokens=True).strip()
        words.append((text, sum(current_entropies) / len(current_entropies)))
    return [(w, e) for w, e in words if w]


def _decode_greedy_with_entropy(audio, processor, model, device: str, language: str = "es") -> list[tuple[str, float]]:
    """One deterministic decode pass, returning (word, mean_token_entropy)."""
    import torch

    inputs = processor(audio, sampling_rate=16000, return_tensors="pt").to(device)
    inputs["input_features"] = inputs["input_features"].to(torch.float16)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            language=language,
            task="transcribe",
            do_sample=False,
            num_beams=1,  # greedy, so per-step scores correspond to the chosen path
            output_scores=True,
            return_dict_in_generate=True,
            max_new_tokens=440,
        )

    token_ids = out.sequences[0][1:]  # drop the leading decoder-start token
    entropies = []
    for step_logits in out.scores:
        probs = torch.softmax(step_logits[0].float(), dim=-1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum().item()
        entropies.append(entropy)
    entropies = entropies[: len(token_ids)]

    token_ids_list = token_ids.tolist()
    tokens = processor.tokenizer.convert_ids_to_tokens(token_ids_list)
    return _group_tokens_into_words(token_ids_list, tokens, entropies, processor.tokenizer)


def _decode_sampled_text(audio, processor, model, device: str, temperature: float, language: str = "es") -> str:
    import torch

    inputs = processor(audio, sampling_rate=16000, return_tensors="pt").to(device)
    inputs["input_features"] = inputs["input_features"].to(torch.float16)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            language=language,
            task="transcribe",
            do_sample=True,
            temperature=temperature,
            max_new_tokens=440,
        )
    return processor.batch_decode(out, skip_special_tokens=True)[0].strip()


def _disagreement_rates(greedy_words: list[str], sampled_texts: list[str]) -> list[float]:
    """Per greedy-word fraction of samples whose aligned word differs.

    Alignment via difflib.SequenceMatcher, word-level (see module docstring).
    """
    n = len(greedy_words)
    disagree_counts = [0] * n

    for sample_text in sampled_texts:
        sample_words = sample_text.split()
        matcher = SequenceMatcher(a=greedy_words, b=sample_words, autojunk=False)
        matched = set()
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                matched.update(range(i1, i2))
        for i in range(n):
            if i not in matched:
                disagree_counts[i] += 1

    n_samples = len(sampled_texts) or 1
    return [c / n_samples for c in disagree_counts]


def _min_max_normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


@dataclass
class SUGDCandidate:
    word: str
    entropy: float
    disagreement: float
    score: float
    count: int = 1  # occurrences aggregated into this candidate (session-history mode only)


def discover(
    audio_path: str,
    device: str = "cuda",
    n_samples: int = N_SAMPLES,
    temperature: float = SAMPLE_TEMPERATURE,
    top_n: int = 20,
    language: str = "es",
    aggregate: str = "occurrence",
) -> list[SUGDCandidate]:
    """Run SUGD on one audio file, return candidates ranked by combined score.

    Note SUGD's documented cold-start limitation (Ch.5 S5.2.3): a term
    spoken for the first time in a session, never having been decoded
    before, cannot be flagged in advance of that first occurrence — this
    function scores uncertainty *within* the given audio's own decode, it
    does not carry state across separate calls/sessions.

    `language` added for exp06 (interpreter-audio discovery comparison,
    2026-08-25): SUGD's method is language-agnostic (it reads Whisper's
    own decoding behavior, not gold text), so pointing it at the human
    interpreter's English audio (`language="en"`) instead of the Spanish
    source works with the same signal, just a different stopword list.

    `aggregate` ("occurrence", default, or "type"): the original scoring
    treats every occurrence of a word as its own candidate, so a term
    spoken five times can occupy five of the `top_n` slots at whatever
    score its single least-favorable occurrence happened to get, and a
    term the model is *consistently* unsure of across repeats gets no
    credit for that consistency. "type" instead groups occurrences by
    surface form within this one session's own audio (a session-history
    signal, not cross-session state -- SUGD's cold-start property from
    the docstring above still holds) and scores each type by its mean
    entropy/disagreement across all its occurrences, so a genuinely
    recurring, persistently-uncertain term is distinguished from a term
    that was merely unlucky once. `count` on the returned candidate is
    the number of occurrences aggregated (1 in "occurrence" mode).
    """
    processor, model = _load_model(device=device)
    audio = _load_audio(audio_path)
    stopwords = _STOPWORDS_BY_LANG.get(language, _STOPWORDS)

    chunk_len = CHUNK_SEC * 16000
    chunks = [audio[i:i + chunk_len] for i in range(0, len(audio), chunk_len) if len(audio[i:i + chunk_len]) > 0] or [audio]

    greedy_words: list[str] = []
    entropies: list[float] = []
    disagreements: list[float] = []
    for chunk in chunks:
        chunk_word_entropies = _decode_greedy_with_entropy(chunk, processor, model, device, language=language)
        chunk_words = [w for w, _ in chunk_word_entropies]
        chunk_entropies = [e for _, e in chunk_word_entropies]

        chunk_sampled_texts = [
            _decode_sampled_text(chunk, processor, model, device, temperature, language=language)
            for _ in range(n_samples)
        ]
        chunk_disagreements = _disagreement_rates(chunk_words, chunk_sampled_texts)

        greedy_words.extend(chunk_words)
        entropies.extend(chunk_entropies)
        disagreements.extend(chunk_disagreements)

    norm_ent = _min_max_normalize(entropies)
    norm_dis = _min_max_normalize(disagreements)

    if aggregate == "type":
        groups: dict[str, list[tuple[float, float, float, float]]] = {}
        for word, ent, dis, ne, nd in zip(greedy_words, entropies, disagreements, norm_ent, norm_dis):
            clean = re.sub(r"[^\wáéíóúñÁÉÍÓÚÑüÜ]", "", word).lower()
            if len(clean) < 3 or clean in stopwords:
                continue
            groups.setdefault(clean, []).append((ent, dis, ne, nd))
        candidates = []
        for clean, occs in groups.items():
            mean_ent = sum(e for e, _, _, _ in occs) / len(occs)
            mean_dis = sum(d for _, d, _, _ in occs) / len(occs)
            mean_ne = sum(ne for _, _, ne, _ in occs) / len(occs)
            mean_nd = sum(nd for _, _, _, nd in occs) / len(occs)
            score = 0.5 * mean_ne + 0.5 * mean_nd
            candidates.append(SUGDCandidate(word=clean, entropy=mean_ent, disagreement=mean_dis,
                                             score=score, count=len(occs)))
    else:
        candidates = []
        for word, ent, dis, ne, nd in zip(greedy_words, entropies, disagreements, norm_ent, norm_dis):
            clean = re.sub(r"[^\wáéíóúñÁÉÍÓÚÑüÜ]", "", word).lower()
            if len(clean) < 3 or clean in stopwords:
                continue
            score = 0.5 * ne + 0.5 * nd
            candidates.append(SUGDCandidate(word=clean, entropy=ent, disagreement=dis, score=score))

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates[:top_n]
