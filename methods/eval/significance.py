"""Generic paired bootstrap significance test over per-utterance scores.

Complements `scripts/common/metrics.paired_bootstrap`, which is specific
to pooled WER. This version works on any paired per-utterance metric
array (TermAcc, COMET-Kiwi, etc.), needed for comparing discovery/ranking
conditions in exp02/exp03 where the metric under comparison isn't WER.
"""

from __future__ import annotations

import random


def paired_bootstrap_mean(
    scores_a: list[float],
    scores_b: list[float],
    n_samples: int = 10_000,
    seed: int = 1234,
) -> dict:
    """Bootstrap test for mean(scores_a) - mean(scores_b) != 0.

    Both lists must be paired (same utterance order, same length) —
    per-utterance scores of the same metric under two conditions (e.g.
    condition A's TermAcc per utterance vs. condition B's).

    Returns observed delta, a 95% CI, and a two-sided bootstrap p-value.
    """
    assert len(scores_a) == len(scores_b), "paired arrays must be same length"
    n = len(scores_a)
    if n == 0:
        return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}

    rng = random.Random(seed)
    observed = sum(scores_a) / n - sum(scores_b) / n

    deltas = []
    idx = list(range(n))
    for _ in range(n_samples):
        sample = [rng.choice(idx) for _ in idx]
        a_mean = sum(scores_a[i] for i in sample) / n
        b_mean = sum(scores_b[i] for i in sample) / n
        deltas.append(a_mean - b_mean)
    deltas.sort()

    lo = deltas[int(0.025 * n_samples)]
    hi = deltas[min(int(0.975 * n_samples), n_samples - 1)]
    if observed > 0:
        crossings = sum(1 for d in deltas if d <= 0)
    else:
        crossings = sum(1 for d in deltas if d >= 0)
    p = min(1.0, 2.0 * crossings / n_samples)

    return {"delta": observed, "ci_low": lo, "ci_high": hi, "p_value": p, "n": n}
