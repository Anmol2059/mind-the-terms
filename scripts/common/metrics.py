"""WER, CER and TermAcc, plus a paired significance test.

All scoring in this repo goes through here so that every arm is measured
identically. Normalisation is delegated to `text_norm` and is not re-implemented
locally.

On TermAcc
----------
`docs/architecture.md` defines it as: of the domain terms present in the
ground-truth transcript, the fraction the ASR system got exactly right. It is
therefore a *recall* over term occurrences, not an accuracy over utterances.

The implementation is occurrence-counted rather than presence-only: if a term
appears three times in the reference and the hypothesis recovers two, that
scores 2/3, not 1/1. Presence-only scoring would hide systematic failures on
repeated terms, which is exactly the failure mode domain biasing is supposed to
fix.

Terms absent from the reference are ignored entirely. That is what makes the
metric robust to distractor-padded glossaries: adding 1000 distractors cannot
inflate TermAcc, it can only hurt WER — which is the trade-off the thesis wants
to measure rather than accidentally launder.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field

import jiwer

from scripts.common.text_norm import normalize_for_wer, tokens_for_term


# --------------------------------------------------------------------------
# WER / CER
# --------------------------------------------------------------------------

def wer(reference: str, hypothesis: str) -> float:
    """Word error rate on a single pair, under WER normalisation."""
    ref, hyp = normalize_for_wer(reference), normalize_for_wer(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return jiwer.wer(ref, hyp)


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate on a single pair, under WER normalisation."""
    ref, hyp = normalize_for_wer(reference), normalize_for_wer(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return jiwer.cer(ref, hyp)


def corpus_wer(references: list[str], hypotheses: list[str]) -> float:
    """Corpus-level WER: total edits over total reference words.

    This is NOT the mean of per-utterance WERs. Averaging per-utterance rates
    over-weights short utterances and is the single most common way ASR results
    get quietly inflated; the pooled figure is the one to report.
    """
    refs = [normalize_for_wer(r) for r in references]
    hyps = [normalize_for_wer(h) for h in hypotheses]
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]
    if not pairs:
        return 0.0
    return jiwer.wer([r for r, _ in pairs], [h for _, h in pairs])


def corpus_cer(references: list[str], hypotheses: list[str]) -> float:
    """Corpus-level CER: total character edits over total reference chars."""
    refs = [normalize_for_wer(r) for r in references]
    hyps = [normalize_for_wer(h) for h in hypotheses]
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]
    if not pairs:
        return 0.0
    return jiwer.cer([r for r, _ in pairs], [h for _, h in pairs])


# --------------------------------------------------------------------------
# TermAcc
# --------------------------------------------------------------------------

def _ngram_counts(tokens: list[str], n: int) -> Counter:
    if n <= 0 or len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


@dataclass
class TermAccResult:
    """Occurrence-level term recall, with the detail needed for error analysis."""

    hits: int = 0
    total: int = 0
    per_term: dict[str, tuple[int, int]] = field(default_factory=dict)
    missed: Counter = field(default_factory=Counter)

    @property
    def score(self) -> float:
        return self.hits / self.total if self.total else 0.0


def term_acc(
    references: list[str],
    hypotheses: list[str],
    glossary: list[str],
) -> TermAccResult:
    """Occurrence-counted recall of glossary terms present in the references.

    Multi-word terms are matched as contiguous token n-grams, so "structural
    funds" only counts when both words appear adjacently and in order.
    """
    # Pre-tokenise the glossary once and bucket by length; matching then costs
    # one n-gram pass per distinct term length rather than one per term.
    by_len: dict[int, dict[tuple[str, ...], str]] = {}
    for term in glossary:
        toks = tuple(tokens_for_term(term))
        if toks:
            by_len.setdefault(len(toks), {})[toks] = term

    result = TermAccResult()
    tally: dict[str, list[int]] = {}

    for ref, hyp in zip(references, hypotheses):
        ref_toks, hyp_toks = tokens_for_term(ref), tokens_for_term(hyp)
        for n, terms in by_len.items():
            ref_ngrams = _ngram_counts(ref_toks, n)
            if not ref_ngrams:
                continue
            hyp_ngrams = _ngram_counts(hyp_toks, n)
            for toks, surface in terms.items():
                need = ref_ngrams.get(toks, 0)
                if not need:
                    continue
                got = min(need, hyp_ngrams.get(toks, 0))
                result.hits += got
                result.total += need
                slot = tally.setdefault(surface, [0, 0])
                slot[0] += got
                slot[1] += need
                if got < need:
                    result.missed[surface] += need - got

    result.per_term = {t: (h, n) for t, (h, n) in tally.items()}
    return result


# --------------------------------------------------------------------------
# Significance
# --------------------------------------------------------------------------

def paired_bootstrap(
    references: list[str],
    hyp_a: list[str],
    hyp_b: list[str],
    n_samples: int = 10_000,
    seed: int = 1234,
) -> dict[str, float]:
    """Paired bootstrap over utterances for WER(a) - WER(b).

    Resamples utterances with replacement, recomputing pooled WER for both
    systems on each resample. Returns the observed delta, a 95% confidence
    interval, and a two-sided p-value for "system B differs from system A".

    Needed because WER gaps of a point or less on a ~1800-utterance test set are
    routinely inside the noise band. Reporting a delta without this cannot
    distinguish a real effect from resampling luck.
    """
    rng = random.Random(seed)

    # Cache per-utterance edit counts once; the bootstrap then only re-sums them.
    def measure(ref: str, hyp: str) -> tuple[float, int]:
        r, h = normalize_for_wer(ref), normalize_for_wer(hyp)
        if not r:
            return 0.0, 0
        out = jiwer.process_words(r, h)
        edits = out.substitutions + out.deletions + out.insertions
        return float(edits), len(r.split())

    stats_a = [measure(r, h) for r, h in zip(references, hyp_a)]
    stats_b = [measure(r, h) for r, h in zip(references, hyp_b)]
    idx = [i for i, (_, n) in enumerate(stats_a) if n > 0]
    if not idx:
        return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}

    def pooled(stats, sample) -> float:
        edits = sum(stats[i][0] for i in sample)
        words = sum(stats[i][1] for i in sample)
        return edits / words if words else 0.0

    observed = pooled(stats_a, idx) - pooled(stats_b, idx)

    deltas = []
    for _ in range(n_samples):
        sample = [rng.choice(idx) for _ in idx]
        deltas.append(pooled(stats_a, sample) - pooled(stats_b, sample))
    deltas.sort()

    lo = deltas[int(0.025 * n_samples)]
    hi = deltas[min(int(0.975 * n_samples), n_samples - 1)]
    # Two-sided p: how often the resampled delta falls on the other side of zero
    # from the observed effect.
    if observed > 0:
        crossings = sum(1 for d in deltas if d <= 0)
    else:
        crossings = sum(1 for d in deltas if d >= 0)
    p = 2.0 * crossings / n_samples

    return {
        "delta": observed,
        "ci_low": lo,
        "ci_high": hi,
        "p_value": min(1.0, p),
    }


def summarize(
    references: list[str],
    hypotheses: list[str],
    glossary: list[str] | None = None,
) -> dict:
    """Metric bundle for one arm, shaped for the per-experiment JSON summary."""
    out = {
        "n_utterances": len(references),
        "wer": corpus_wer(references, hypotheses),
        "cer": corpus_cer(references, hypotheses),
    }
    if glossary:
        ta = term_acc(references, hypotheses, glossary)
        out["term_acc"] = ta.score
        out["term_occurrences"] = ta.total
        out["term_hits"] = ta.hits
        out["top_missed"] = ta.missed.most_common(25)
    return out
