"""exp18 (part 2): evaluate four confidence signals as word-level ASR error
detectors, individually and combined.

The question this answers, which no prior experiment in this thesis does
------------------------------------------------------------------------
Every discovery method here is a heuristic for "which words did the ASR
get wrong." They have only ever been compared through their downstream
injection effect, never head-to-head as error detectors on identical
words. This does that, with standard detection metrics, cross-validated
by session so no session's words appear in both train and test.

Signals compared (all extracted from the SAME decode, see extract_signals.py):
  decoder_entropy     -- output-distribution entropy (SUGD signal 1)
  neg_log_prob        -- standard softmax-confidence baseline
  attention_entropy   -- cross-attention spread over audio frames (exp16)
  sample_disagreement -- 5-sample temperature disagreement (SUGD signal 2)

Plus a logistic-regression COMBINATION of all four, cross-validated by
session (GroupKFold), to test complementarity: does combining beat the
best individual signal? That is the question that matters for discovery
and that ranking signals individually cannot answer.

Label cleaning is applied by default, per exp19's audit
(results/tables/exp19_statistical_rigor.md), which found 58.6% of raw
difflib "wrong" labels are artifacts: digit-vs-words formatting mismatches
(EPIC gold spells numbers as words, Whisper emits digits) and
chunk-boundary word fragments. Reported both ways so the effect of
cleaning is visible rather than assumed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

RESULTS_DIR = REPO_ROOT / "experiments/exp18_word_error_detection/results"
SIGNALS = ["decoder_entropy", "neg_log_prob", "attention_entropy", "sample_disagreement"]


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.casefold())
    return "".join(c for c in s if unicodedata.category(c) != "Mn").strip(".,;:!?¿¡\"'()")


def is_label_noise(word: str) -> bool:
    """Digit-formatting and short fragments -- see exp19's labeler audit."""
    n = _norm(word)
    return bool(re.fullmatch(r"[\d.,%]+", n)) or len(n) <= 4


def auc(pos: np.ndarray, neg: np.ndarray, rng, n: int = 200000) -> float:
    """P(a randomly chosen error scores higher than a randomly chosen correct word)."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    a = rng.choice(pos, n)
    b = rng.choice(neg, n)
    return float((a > b).mean() + 0.5 * (a == b).mean())


def load_records(paths: list[Path]) -> list[dict]:
    recs = []
    seen = set()
    for p in paths:
        raw = json.loads(p.read_text())
        for r in (raw["records"] if isinstance(raw, dict) else raw):
            if r["source_text_id"] in seen:
                continue
            seen.add(r["source_text_id"])
            recs.append(r)
    return recs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="*", type=Path, default=None)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-label-noise", action="store_true",
                    help="Skip exp19's label cleaning (report the uncleaned view too).")
    args = ap.parse_args()

    paths = args.inputs or sorted(RESULTS_DIR.glob("signals_*.json")) or sorted(RESULTS_DIR.glob(".checkpoint_signals*.json"))
    if not paths:
        print(f"No extracted signals found in {RESULTS_DIR}. Run extract_signals.py first.")
        return 1
    recs = load_records(paths)
    print(f"Loaded {len(recs)} sessions from {[p.name for p in paths]}")

    rows, groups, labels = [], [], []
    n_dropped = 0
    for r in recs:
        for w in r["words"]:
            if not args.keep_label_noise and is_label_noise(w["word"]):
                n_dropped += 1
                continue
            if any(s not in w for s in SIGNALS):
                continue
            rows.append([float(w[s]) for s in SIGNALS])
            groups.append(r["source_text_id"])
            labels.append(0 if w["correct"] else 1)  # 1 = ERROR (the positive class)

    X = np.array(rows); y = np.array(labels); g = np.array(groups)
    print(f"{len(y)} words after {'no ' if args.keep_label_noise else ''}cleaning "
          f"({n_dropped} dropped as label noise); {y.sum()} errors ({y.mean()*100:.1f}%)")
    if y.sum() < 20:
        print("Too few errors to evaluate."); return 1

    rng = np.random.default_rng(args.seed)
    print(f"\n{'signal':<22}{'AUC':>8}{'mean(err)':>12}{'mean(ok)':>11}")
    individual = {}
    for i, s in enumerate(SIGNALS):
        a = auc(X[y == 1, i], X[y == 0, i], rng)
        individual[s] = a
        print(f"{s:<22}{a:>8.3f}{X[y==1,i].mean():>12.4f}{X[y==0,i].mean():>11.4f}")

    # --- combination, cross-validated by session ---
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    gkf = GroupKFold(n_splits=min(args.folds, len(set(g))))
    oof = np.zeros(len(y))
    for tr, te in gkf.split(X, y, groups=g):
        pipe = Pipeline([("sc", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                                    random_state=args.seed))])
        pipe.fit(X[tr], y[tr])
        oof[te] = pipe.predict_proba(X[te])[:, 1]
    comb_auc = auc(oof[y == 1], oof[y == 0], rng)
    best_single = max(individual, key=lambda k: individual[k])
    print(f"\n{'COMBINED (5-fold CV)':<22}{comb_auc:>8.3f}")
    print(f"  best individual: {best_single} ({individual[best_single]:.3f})")
    print(f"  complementarity gain: {comb_auc - individual[best_single]:+.3f}")

    # permutation test on the combined AUC
    perm = []
    for _ in range(1000):
        yp = rng.permutation(y)
        perm.append(auc(oof[yp == 1], oof[yp == 0], rng, n=20000))
    perm = np.array(perm)
    p_comb = (perm >= comb_auc).mean()
    print(f"  permutation p (combined AUC vs shuffled labels): {p_comb:.4f}")

    # pairwise signal correlations -- are they actually independent?
    print("\nSignal correlation matrix (independence check):")
    print(f"{'':<22}" + "".join(f"{s[:12]:>14}" for s in SIGNALS))
    for i, s in enumerate(SIGNALS):
        print(f"{s:<22}" + "".join(f"{np.corrcoef(X[:,i],X[:,j])[0,1]:>14.3f}" for j in range(len(SIGNALS))))

    pipe = Pipeline([("sc", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=args.seed))])
    pipe.fit(X, y)
    coefs = dict(zip(SIGNALS, pipe.named_steps["clf"].coef_[0].tolist()))
    print("\nCombination coefficients (standardized):")
    for k, v in sorted(coefs.items(), key=lambda kv: -abs(kv[1])):
        print(f"  {k:<22}{v:+.4f}")

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = RESULTS_DIR / f"detection_eval_{ts}.json"
    out.write_text(json.dumps({
        "n_sessions": len(recs), "n_words": int(len(y)), "n_errors": int(y.sum()),
        "error_rate": float(y.mean()), "label_cleaning_applied": not args.keep_label_noise,
        "n_dropped_label_noise": n_dropped,
        "individual_auc": individual, "combined_auc_cv": comb_auc,
        "best_individual": best_single,
        "complementarity_gain": comb_auc - individual[best_single],
        "permutation_p_combined": float(p_comb),
        "combination_coefficients": coefs,
    }, indent=2))
    print(f"\nWritten: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
