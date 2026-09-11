"""exp19a: multiple-comparisons correction across every significance test
reported in this thesis.

Reviewer concern this addresses
--------------------------------
This thesis reports dozens of independent paired-bootstrap significance
tests (exp02 through exp16), each evaluated against an uncorrected
alpha=0.05. Across ~30 tests, roughly 1.5 "significant" results are
expected by chance alone even if no real effect exists anywhere. No
correction for multiple comparisons has been applied anywhere, and some
comparisons were exploratory (chosen after seeing earlier results) rather
than pre-registered.

This script applies Benjamini-Hochberg FDR correction across the full
family of tests and reports which findings survive, so the thesis can
state corrected significance rather than a collection of uncorrected
p-values.

The p-values below are transcribed from this repo's own result JSONs and
results/tables/*.md write-ups. Each is tagged as PLANNED (one of the
thesis's originally-scoped comparisons) or EXPLORATORY (a follow-up
chosen after seeing an earlier result), because that distinction matters
for how a reviewer should read them and is currently undocumented.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "experiments/exp19_statistical_rigor/results"

# (experiment, comparison, p_value, planned/exploratory, direction)
TESTS = [
    # --- exp02/exp02b: discovery fusion conditions, COMET-Kiwi cost vs baseline
    ("exp02b", "SUGD alone vs baseline (COMET-Kiwi cost)", 0.2528, "planned", "n.s."),
    ("exp02b", "SUGD+LLM vs baseline (COMET-Kiwi cost)", 0.6498, "planned", "n.s."),
    ("exp02b", "3-method fusion vs baseline (COMET-Kiwi cost)", 0.0530, "planned", "borderline"),
    ("exp02b", "SUGD+TF-IDF vs baseline (COMET-Kiwi cost)", 0.0038, "planned", "significant cost"),
    # --- exp03: ranking conditions
    ("exp03", "unranked vs baseline", 0.012, "planned", "significant cost"),
    ("exp03", "WER-proxy ranking vs baseline", 0.0001, "planned", "significant cost"),
    ("exp03", "comet_delta ranking vs baseline", 0.317, "planned", "n.s."),
    # --- exp04 family: injection mechanisms
    ("exp04", "logit-only fixed vs baseline", 0.0116, "planned", "significant cost"),
    ("exp04", "dynamic policy (fused) vs baseline", 0.128, "planned", "n.s."),
    ("exp04b", "SUGD+dynamic vs baseline", 0.1124, "planned", "n.s."),
    ("exp04c", "SUGD+LLM+dynamic vs baseline", 0.3436, "planned", "n.s."),
    # --- exp07/08/09: proposed architectures
    ("exp07", "RAGM+dynamic vs baseline", 0.0190, "exploratory", "significant cost"),
    ("exp08", "weighted fusion held-out vs baseline", 0.1556, "exploratory", "n.s."),
    ("exp09", "roundtrip fusion vs baseline", 0.0656, "exploratory", "borderline"),
    # --- finetune
    ("finetune", "LoRA single-split vs baseline", 0.28, "planned", "n.s."),
    # --- exp12: ASR-side push check, 9 glossaries x 2 mechanisms (18 tests)
    ("exp12", "tfidf prompt vs baseline", 0.0000, "exploratory", "significant GAIN"),
    ("exp12", "tfidf logit vs baseline", 0.0140, "exploratory", "significant loss"),
    ("exp12", "fused_sugd_tfidf prompt vs baseline", 0.0110, "exploratory", "significant GAIN"),
    ("exp12", "fused_sugd_tfidf logit vs baseline", 0.1404, "exploratory", "n.s."),
    ("exp12", "fused prompt vs baseline", 0.3798, "exploratory", "n.s."),
    ("exp12", "fused logit vs baseline", 0.1040, "exploratory", "n.s."),
    ("exp12", "fused_sugd_llm prompt vs baseline", 1.0000, "exploratory", "n.s."),
    ("exp12", "fused_sugd_llm logit vs baseline", 0.6268, "exploratory", "n.s."),
    ("exp12", "llm_proposal prompt vs baseline", 0.7952, "exploratory", "n.s."),
    ("exp12", "llm_proposal logit vs baseline", 0.2498, "exploratory", "n.s."),
    ("exp12", "fused_sugd_llm_roundtrip prompt vs baseline", 0.0288, "exploratory", "significant loss"),
    ("exp12", "fused_sugd_llm_roundtrip logit vs baseline", 0.5142, "exploratory", "n.s."),
    ("exp12", "ragm prompt vs baseline", 0.4828, "exploratory", "n.s."),
    ("exp12", "ragm logit vs baseline", 0.0482, "exploratory", "significant loss"),
    ("exp12", "sugd prompt vs baseline", 0.4098, "exploratory", "n.s."),
    ("exp12", "sugd logit vs baseline", 0.0156, "exploratory", "significant loss"),
    ("exp12", "roundtrip prompt vs baseline", 0.2702, "exploratory", "n.s."),
    ("exp12", "roundtrip logit vs baseline", 0.0000, "exploratory", "significant loss"),
    # --- exp13: grounded-glossary bugfix retest
    ("exp13", "fused_sugd_llm_grounded prompt vs baseline", 0.4300, "exploratory", "n.s."),
    ("exp13", "fused_sugd_llm_grounded logit vs baseline", 0.2986, "exploratory", "n.s."),
    # --- exp15/exp12-gemini: new discovery method
    ("exp12", "fused_sugd_gemini prompt vs baseline (ASR-side)", 0.0052, "exploratory", "significant GAIN"),
    ("exp12", "fused_sugd_gemini logit vs baseline (ASR-side)", 0.8012, "exploratory", "n.s."),
    # --- exp16: acoustic confusability
    ("exp16", "acoustic confusability: wrong vs correct words", 0.0000, "exploratory", "significant"),
    # --- exp17: small-ASR
    ("exp17", "whisper-small prompt vs baseline (n=20 sample)", 0.0064, "exploratory", "significant loss"),
]


def benjamini_hochberg(pvals: list[float], alpha: float = 0.05) -> list[bool]:
    """Return per-test survival under BH FDR control at level alpha."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    survive = [False] * m
    max_k = -1
    for rank, idx in enumerate(order, start=1):
        if pvals[idx] <= alpha * rank / m:
            max_k = rank
    if max_k > 0:
        for rank, idx in enumerate(order, start=1):
            if rank <= max_k:
                survive[idx] = True
    return survive


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pvals = [t[2] for t in TESTS]
    m = len(pvals)
    uncorrected = [p < 0.05 for p in pvals]
    survive = benjamini_hochberg(pvals, alpha=0.05)

    print(f"Family of {m} significance tests collected across the whole thesis.")
    print(f"Uncorrected p<0.05: {sum(uncorrected)}")
    print(f"Surviving Benjamini-Hochberg FDR at q=0.05: {sum(survive)}")
    print(f"Expected false positives at uncorrected alpha=0.05 if no effects existed: {0.05*m:.1f}\n")

    print(f"{'exp':<10}{'comparison':<52}{'p':>9}  {'kind':<12}{'uncorr':<8}{'FDR':<6}")
    for (exp, comp, p, kind, _d), u, s in sorted(zip(TESTS, uncorrected, survive), key=lambda z: z[0][2]):
        print(f"{exp:<10}{comp[:50]:<52}{p:>9.4f}  {kind:<12}{'YES' if u else '-':<8}{'YES' if s else '-':<6}")

    lost = [(t, u, s) for t, u, s in zip(TESTS, uncorrected, survive) if u and not s]
    print(f"\n{len(lost)} finding(s) significant uncorrected but NOT surviving FDR correction:")
    for t, _u, _s in lost:
        print(f"  - {t[0]}: {t[1]} (p={t[2]:.4f}, {t[3]})")

    out = RESULTS_DIR / "fdr_correction.json"
    out.write_text(json.dumps({
        "n_tests": m, "alpha": 0.05,
        "n_uncorrected_significant": sum(uncorrected),
        "n_surviving_fdr": sum(survive),
        "expected_false_positives_uncorrected": 0.05 * m,
        "tests": [{"experiment": t[0], "comparison": t[1], "p": t[2], "kind": t[3],
                   "direction": t[4], "significant_uncorrected": u, "survives_fdr": s}
                  for t, u, s in zip(TESTS, uncorrected, survive)],
    }, indent=2))
    print(f"\nWritten: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
