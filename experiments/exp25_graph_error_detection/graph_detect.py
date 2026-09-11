"""exp25: graph-structured word-level ASR error detection across model scale.

Why this is worth running when exp11's graph-MoE failed
-------------------------------------------------------
exp11 built a graph over GLOSSARY CANDIDATES with oracle labels that exp11's
own permutation test showed were noise -- the real oracle scored BELOW the
shuffled null. That was a data problem, not a verdict on graphs.

The repo also carries a claim that "a GNN is not justified for error detection"
because errors are bursty (11x lag-1) but context features add only
+0.001-0.009 AUC. **No script in this repository produces those numbers**
(see results/tables/exp21_cross_model_generalization.md, Finding 5), and
whatever produced them ran on `large-v3` alone -- a 2.65%-error model whose
errors are sparse and isolated by construction. exp21 established that
`large-v3` is the ATYPICAL model on this ladder.

This experiment asks the question properly, on all five scales
(2.65% -> 33.42% error rate) with exp18's audited labels:

  1. Is there graph structure to exploit, and does it grow as errors densify?
  2. Do graph features beat the per-word fused detector -- with a
     non-overlapping CI, not a decimal-place gain?

Graph construction
------------------
Nodes are decoded words within a session. Three edge types, each motivated by a
measured phenomenon rather than assumed:

  * TEMPORAL   adjacency (+/- w).   Errors cluster in badly-decoded regions.
  * LEXICAL    same word type elsewhere in the session. Whisper fails
               CONSISTENTLY on a given rare term -- if one instance is wrong
               the others likely are, and that is information the per-word
               signals cannot see.
  * SIMILARITY k-nearest neighbours in signal space within the session.

Features are neighbour AGGREGATES of the per-word signals (mean/max over each
edge type). This is one round of graph message passing computed in closed form;
if a single hop cannot beat the per-word baseline, a deeper GNN will not either,
and that is the cheap result worth having first.

CPU-only. Consumes exp18's extracted signals; no decoding.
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

EXP18 = REPO_ROOT / "experiments/exp18_word_error_detection/results"
OUT_DIR = REPO_ROOT / "experiments/exp25_graph_error_detection/results"
SIGNALS = ["decoder_entropy", "neg_log_prob", "attention_entropy", "sample_disagreement"]

MODELS = [
    ("whisper-tiny", "39M", ".checkpoint_signals_whisper-tiny_shard*.json"),
    ("whisper-base", "74M", ".checkpoint_signals_whisper-base_shard*.json"),
    ("whisper-small", "244M", ".checkpoint_signals_whisper-small_shard*.json"),
    ("whisper-medium", "769M", ".checkpoint_signals_whisper-medium_shard*.json"),
    ("whisper-large-v3", "1.55B", ".checkpoint_signals_shard*of*.json"),
]


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.casefold())
    return "".join(c for c in s if unicodedata.category(c) != "Mn").strip(".,;:!?¿¡\"'()")


def is_label_noise(word: str) -> bool:
    n = _norm(word)
    return bool(re.fullmatch(r"[\d.,%]+", n)) or len(n) <= 4


def auc(pos, neg, rng, n: int = 200000) -> float:
    if len(pos) < 3 or len(neg) < 3:
        return float("nan")
    a, b = rng.choice(pos, n), rng.choice(neg, n)
    return float((a > b).mean() + 0.5 * (a == b).mean())


def load_sessions(glob: str):
    """-> list of sessions, each a dict with per-word arrays IN DECODE ORDER.

    Order matters here in a way it did not for exp18/exp21: the temporal edges
    are the whole point, so words are kept sequential rather than pooled.
    """
    paths = sorted(EXP18.glob(glob))
    paths = [p for p in paths if "whisper" not in p.name or "whisper" in glob]
    out, seen = [], set()
    for p in paths:
        raw = json.loads(p.read_text())
        for r in (raw["records"] if isinstance(raw, dict) else raw):
            if r["source_text_id"] in seen:
                continue
            seen.add(r["source_text_id"])
            keep = [w for w in r["words"]
                    if not is_label_noise(w["word"]) and all(s in w for s in SIGNALS)]
            if len(keep) < 5:
                continue
            out.append({
                "sid": r["source_text_id"],
                "X": np.array([[float(w[s]) for s in SIGNALS] for w in keep]),
                "y": np.array([0 if w["correct"] else 1 for w in keep]),
                "types": [_norm(w["word"]) for w in keep],
            })
    return out


def burstiness(sessions, max_lag: int = 4):
    """P(error at i | error at i-lag) / P(error), within sessions."""
    base = np.concatenate([s["y"] for s in sessions]).mean()
    lifts = {}
    for lag in range(1, max_lag + 1):
        num = den = 0
        for s in sessions:
            y = s["y"]
            if len(y) <= lag:
                continue
            prev, cur = y[:-lag], y[lag:]
            den += prev.sum()
            num += cur[prev == 1].sum()
        lifts[lag] = (num / den / base) if den and base else float("nan")
    return base, lifts


def lexical_consistency(sessions):
    """P(error | another instance of the SAME word type in this session is wrong)
    over P(error). Tests whether ASR failures are type-consistent."""
    num = den = 0
    base = np.concatenate([s["y"] for s in sessions]).mean()
    for s in sessions:
        idx_by_type: dict[str, list[int]] = {}
        for i, t in enumerate(s["types"]):
            idx_by_type.setdefault(t, []).append(i)
        for t, ii in idx_by_type.items():
            if len(ii) < 2:
                continue
            for i in ii:
                others = [j for j in ii if j != i]
                if any(s["y"][j] == 1 for j in others):
                    den += 1
                    num += s["y"][i]
    return (num / den / base) if den and base else float("nan"), den


def graph_features(s, window: int = 2, knn: int = 5):
    """One hop of message passing, closed form. Returns neighbour aggregates."""
    X, types = s["X"], s["types"]
    n, d = X.shape
    Z = (X - X.mean(0)) / (X.std(0) + 1e-8)
    feats = []

    # TEMPORAL: mean and max over a +/- window, excluding self
    tmp_mean = np.zeros((n, d)); tmp_max = np.zeros((n, d))
    for i in range(n):
        lo, hi = max(0, i - window), min(n, i + window + 1)
        nb = [j for j in range(lo, hi) if j != i]
        if nb:
            tmp_mean[i] = Z[nb].mean(0); tmp_max[i] = Z[nb].max(0)
        else:
            tmp_mean[i] = Z[i]; tmp_max[i] = Z[i]
    feats += [tmp_mean, tmp_max]

    # LEXICAL: mean over other instances of the same word type
    lex = np.zeros((n, d)); has_lex = np.zeros((n, 1))
    idx_by_type: dict[str, list[int]] = {}
    for i, t in enumerate(types):
        idx_by_type.setdefault(t, []).append(i)
    for t, ii in idx_by_type.items():
        if len(ii) < 2:
            for i in ii:
                lex[i] = Z[i]
            continue
        for i in ii:
            others = [j for j in ii if j != i]
            lex[i] = Z[others].mean(0); has_lex[i] = 1.0
    feats += [lex, has_lex]

    # SIMILARITY: kNN in signal space within the session
    sim = np.zeros((n, d))
    if n > knn + 1:
        D = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
        np.fill_diagonal(D, np.inf)
        nn = np.argsort(D, axis=1)[:, :knn]
        sim = Z[nn].mean(1)
    else:
        sim = Z.copy()
    feats.append(sim)

    # session-level context: how bad is this decode overall
    feats.append(np.repeat(Z.mean(0)[None, :], n, axis=0))
    return np.hstack(feats)


def cv_auc(X, y, groups, rng, seed, n_boot, boot_groups=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(y))
    for tr, te in gkf.split(X, y, groups=groups):
        pipe = Pipeline([("sc", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=3000, class_weight="balanced",
                                                    random_state=seed))])
        pipe.fit(X[tr], y[tr])
        oof[te] = pipe.predict_proba(X[te])[:, 1]
    point = auc(oof[y == 1], oof[y == 0], rng)
    uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        ii = np.concatenate([idx[g] for g in pick])
        yy, oo = y[ii], oof[ii]
        if yy.sum() < 3 or (1 - yy).sum() < 3:
            continue
        boots.append(auc(oo[yy == 1], oo[yy == 0], rng, n=20000))
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return point, float(lo), float(hi), oof


def paired_gain_ci(oof_a, oof_b, y, groups, rng, n_boot):
    """Bootstrap CI on the AUC DIFFERENCE, resampling the same sessions for
    both models. A paired CI is the right test -- the two detectors are scored
    on identical words, so their errors are correlated and independent CIs
    would be far too wide."""
    uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        ii = np.concatenate([idx[g] for g in pick])
        yy = y[ii]
        if yy.sum() < 3 or (1 - yy).sum() < 3:
            continue
        a = auc(oof_a[ii][yy == 1], oof_a[ii][yy == 0], rng, n=20000)
        b = auc(oof_b[ii][yy == 1], oof_b[ii][yy == 0], rng, n=20000)
        diffs.append(b - a)
    if not diffs:
        return float("nan"), float("nan"), float("nan")
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(np.mean(diffs)), float(lo), float(hi)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--knn", type=int, default=5)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    report = []
    for name, params, glob in MODELS:
        sessions = load_sessions(glob)
        if len(sessions) < 100:
            print(f"[skip] {name}: only {len(sessions)} sessions")
            continue
        y = np.concatenate([s["y"] for s in sessions])
        groups = np.concatenate([np.full(len(s["y"]), s["sid"]) for s in sessions])
        Xw = np.vstack([s["X"] for s in sessions])
        Xg = np.vstack([graph_features(s, args.window, args.knn) for s in sessions])

        print("=" * 78)
        print(f"{name} ({params})  {len(sessions)} sessions, {len(y)} words, "
              f"{y.mean()*100:.2f}% errors")
        print("=" * 78)

        base_rate, lifts = burstiness(sessions)
        lex_lift, lex_n = lexical_consistency(sessions)
        print("  burstiness (P(err|err at lag)/P(err)):  " +
              "  ".join(f"lag{k}={v:.2f}" for k, v in lifts.items()))
        print(f"  lexical consistency lift: {lex_lift:.2f}  (n={lex_n} repeated-type words)")

        a_w, lo_w, hi_w, oof_w = cv_auc(Xw, y, groups, rng, args.seed, args.boot)
        a_g, lo_g, hi_g, oof_g = cv_auc(np.hstack([Xw, Xg]), y, groups, rng,
                                        args.seed, args.boot)
        gain, glo, ghi = paired_gain_ci(oof_w, oof_g, y, groups, rng, args.boot)
        sig = glo > 0
        print(f"  per-word fused   : {a_w:.4f} [{lo_w:.4f}, {hi_w:.4f}]")
        print(f"  + graph features : {a_g:.4f} [{lo_g:.4f}, {hi_g:.4f}]")
        print(f"  PAIRED gain      : {gain:+.4f} [{glo:+.4f}, {ghi:+.4f}]"
              f"  {'SIGNIFICANT' if sig else 'not significant'}")
        print()

        report.append({"model": name, "params": params, "n_sessions": len(sessions),
                       "n_words": int(len(y)), "error_rate": float(y.mean()),
                       "burstiness_lift": lifts, "lexical_consistency_lift": lex_lift,
                       "lexical_n": int(lex_n),
                       "auc_per_word": a_w, "ci_per_word": [lo_w, hi_w],
                       "auc_graph": a_g, "ci_graph": [lo_g, hi_g],
                       "paired_gain": gain, "paired_gain_ci": [glo, ghi],
                       "significant": bool(sig)})

    if report:
        print("=" * 78)
        print("SUMMARY: does graph structure help, and where?")
        print("=" * 78)
        print(f"{'model':<20}{'err%':>7}{'lag1':>7}{'lex':>7}{'per-word':>10}"
              f"{'graph':>9}{'gain':>10}{'sig':>6}")
        for r in report:
            print(f"{r['model']:<20}{r['error_rate']*100:>6.2f}%"
                  f"{r['burstiness_lift'][1]:>7.2f}{r['lexical_consistency_lift']:>7.2f}"
                  f"{r['auc_per_word']:>10.4f}{r['auc_graph']:>9.4f}"
                  f"{r['paired_gain']:>+10.4f}{'  YES' if r['significant'] else '   no':>6}")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        out = OUT_DIR / f"graph_detect_{ts}.json"
        out.write_text(json.dumps({"models": report, "window": args.window,
                                   "knn": args.knn, "n_bootstrap": args.boot,
                                   "seed": args.seed}, indent=2))
        print(f"\nWritten: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
