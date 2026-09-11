"""exp21: does word-level error detection transfer across ASR model scale?

Why this script exists
----------------------
exp21's numbers -- the signal-ranking inversion, the rank-normalization
transfer fix, the fusion-helps-weak-models result -- were originally produced
ad hoc and never committed as runnable code, so the single most publishable
result in this repo was not reproducible from it. This is that code.

It consumes exp18's already-extracted per-word signals for every Whisper scale
(tiny 39M -> base 74M -> small 244M -> medium 769M -> large-v3 1.55B) and is
CPU-only: no decoding, no GPU. Models with no extraction on disk are skipped,
so it can be run now for a partial curve and re-run unchanged when the
remaining extractions land.

What it computes
----------------
1. Per-model AUC per signal, with session-level cluster bootstrap 95% CIs.
   The cluster bootstrap is the point: words within a session are not
   independent (exp19 found errors are bursty), so a naive word-level CI is
   anticonservative and would manufacture significance.
2. The inversion test: for each pair of models, whether the ordering of
   `decoder_entropy` vs `sample_disagreement` flips, and whether the CIs of
   the flipped pair overlap. A flip with overlapping CIs is not a finding.
3. Fusion vs best single signal, per model, cross-validated by session.
4. The cross-model transfer matrix: fit on model A, score model B, under
   (a) raw signal values and (b) per-model rank normalization. Rank
   normalization is the proposed fix; the raw row is the control that shows
   why it is needed.

Rank normalization
------------------
Each signal is replaced by its within-model rank percentile over that model's
own words. Entropy on tiny and entropy on large-v3 are not on a comparable
scale -- a 33% error-rate model and a 2.7% error-rate model put their mass in
different places -- so a decision boundary fitted in raw units on one is
meaningless on the other. Ranks are scale-free and comparable by construction,
and computing them needs only the target model's own unlabelled decode, so
this stays deployable rather than an oracle.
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
OUT_DIR = REPO_ROOT / "experiments/exp21_cross_model_generalization/results"
SIGNALS = ["decoder_entropy", "neg_log_prob", "attention_entropy", "sample_disagreement"]

# display name -> checkpoint glob. large-v3 was extracted before the multi-model
# runs and so has no model name in its filename.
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
    """exp19's labeler audit: digit-formatting mismatches and short fragments."""
    n = _norm(word)
    return bool(re.fullmatch(r"[\d.,%]+", n)) or len(n) <= 4


def auc(pos: np.ndarray, neg: np.ndarray, rng, n: int = 200000) -> float:
    if len(pos) < 3 or len(neg) < 3:
        return float("nan")
    a, b = rng.choice(pos, n), rng.choice(neg, n)
    return float((a > b).mean() + 0.5 * (a == b).mean())


def load_model(glob: str, min_sessions: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """-> (X, y, session_ids), or None if this model has too little on disk."""
    paths = sorted(EXP18.glob(glob))
    # large-v3's glob would also catch the named checkpoints; exclude them
    paths = [p for p in paths if "whisper" not in p.name or "whisper" in glob]
    recs, seen = [], set()
    for p in paths:
        raw = json.loads(p.read_text())
        for r in (raw["records"] if isinstance(raw, dict) else raw):
            if r["source_text_id"] in seen:
                continue
            seen.add(r["source_text_id"])
            recs.append(r)
    if len(recs) < min_sessions:
        return None
    rows, y, sess = [], [], []
    for r in recs:
        for w in r["words"]:
            if is_label_noise(w["word"]) or any(s not in w for s in SIGNALS):
                continue
            rows.append([float(w[s]) for s in SIGNALS])
            y.append(0 if w["correct"] else 1)
            sess.append(r["source_text_id"])
    if not rows:
        return None
    return np.array(rows), np.array(y), np.array(sess)


def rank_normalize(X: np.ndarray) -> np.ndarray:
    """Within-model rank percentile per column, ties averaged."""
    out = np.empty_like(X, dtype=float)
    n = X.shape[0]
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="mergesort")
        ranks = np.empty(n, dtype=float)
        ranks[order] = np.arange(n, dtype=float)
        # average ties so equal values get equal scores
        vals = X[order, j]
        start = 0
        for i in range(1, n + 1):
            if i == n or vals[i] != vals[start]:
                ranks[order[start:i]] = (start + i - 1) / 2.0
                start = i
        out[:, j] = ranks / max(n - 1, 1)
    return out


def cluster_bootstrap_ci(x: np.ndarray, y: np.ndarray, sess: np.ndarray,
                         rng, n_boot: int) -> tuple[float, float]:
    uniq = np.unique(sess)
    idx = {s: np.where(sess == s)[0] for s in uniq}
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        ii = np.concatenate([idx[s] for s in pick])
        yy, xx = y[ii], x[ii]
        if yy.sum() < 3 or (1 - yy).sum() < 3:
            continue
        boots.append(auc(xx[yy == 1], xx[yy == 0], rng, n=20000))
    if not boots:
        return float("nan"), float("nan")
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def fused_oof(X: np.ndarray, y: np.ndarray, sess: np.ndarray, seed: int) -> np.ndarray:
    """Out-of-fold fused score, grouped by session so no session leaks."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    gkf = GroupKFold(n_splits=min(5, len(set(sess))))
    oof = np.zeros(len(y))
    for tr, te in gkf.split(X, y, groups=sess):
        pipe = Pipeline([("sc", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                                    random_state=seed))])
        pipe.fit(X[tr], y[tr])
        oof[te] = pipe.predict_proba(X[te])[:, 1]
    return oof


def fit_full(X: np.ndarray, y: np.ndarray, seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    pipe = Pipeline([("sc", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                                random_state=seed))])
    pipe.fit(X, y)
    return pipe


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boot", type=int, default=300, help="cluster bootstrap resamples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-sessions", type=int, default=100,
                    help="skip models with fewer extracted sessions (partial runs)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    loaded = []
    print(f"{'model':<20}{'params':>8}{'sessions':>10}{'words':>10}{'errors':>9}{'err%':>8}")
    print("-" * 65)
    for name, params, glob in MODELS:
        got = load_model(glob, args.min_sessions)
        if got is None:
            n = len(sorted(EXP18.glob(glob)))
            print(f"{name:<20}{params:>8}{'-- incomplete, skipped --':>37}")
            continue
        X, y, sess = got
        loaded.append({"name": name, "params": params, "X": X, "y": y, "sess": sess})
        print(f"{name:<20}{params:>8}{len(set(sess)):>10}{len(y):>10}{int(y.sum()):>9}"
              f"{y.mean()*100:>7.2f}%")

    if not loaded:
        print("\nNo model has a complete extraction yet.")
        return 1

    # ---- 1. per-model AUC per signal, cluster-bootstrap CIs ---------------
    print("\n" + "=" * 78)
    print("1. AUC per signal, by model scale (session-cluster bootstrap 95% CI)")
    print("=" * 78)
    header = f"{'signal':<22}" + "".join(f"{m['name'].replace('whisper-',''):>26}" for m in loaded)
    print(header)
    per_model = {}
    for m in loaded:
        per_model[m["name"]] = {}
        for i, s in enumerate(SIGNALS):
            point = auc(m["X"][m["y"] == 1, i], m["X"][m["y"] == 0, i], rng)
            lo, hi = cluster_bootstrap_ci(m["X"][:, i], m["y"], m["sess"], rng, args.boot)
            per_model[m["name"]][s] = {"auc": point, "ci_low": lo, "ci_high": hi}
    for s in SIGNALS:
        cells = ""
        for m in loaded:
            a = per_model[m["name"]][s]
            best = max(per_model[m["name"]], key=lambda k: per_model[m["name"]][k]["auc"])
            mark = "*" if s == best else " "
            cells += f"{a['auc']:>8.3f}{mark}[{a['ci_low']:.3f},{a['ci_high']:.3f}]"
        print(f"{s:<22}{cells}")
    print("\n* = best signal for that model. A flip of the starred signal across")
    print("  columns is the inversion; check CI overlap below before believing it.")

    # ---- 2. inversion test with CI overlap -------------------------------
    print("\n" + "=" * 78)
    print("2. Inversion test: decoder_entropy vs sample_disagreement")
    print("=" * 78)
    inversions = []
    print(f"{'model':<20}{'entropy':>22}{'disagreement':>24}{'winner':>18}")
    for m in loaded:
        e = per_model[m["name"]]["decoder_entropy"]
        d = per_model[m["name"]]["sample_disagreement"]
        winner = "decoder_entropy" if e["auc"] > d["auc"] else "sample_disagreement"
        overlap = not (e["ci_low"] > d["ci_high"] or d["ci_low"] > e["ci_high"])
        inversions.append({"model": m["name"], "winner": winner, "ci_overlap": overlap,
                           "entropy": e, "disagreement": d})
        print(f"{m['name']:<20}{e['auc']:>9.3f}[{e['ci_low']:.3f},{e['ci_high']:.3f}]"
              f"{d['auc']:>11.3f}[{d['ci_low']:.3f},{d['ci_high']:.3f}]"
              f"{winner:>18}{'  (CIs OVERLAP)' if overlap else ''}")
    winners = {i["winner"] for i in inversions}
    if len(winners) > 1:
        clean = [i for i in inversions if not i["ci_overlap"]]
        print(f"\nINVERSION PRESENT: the best signal changes with scale "
              f"({len(clean)}/{len(inversions)} models with non-overlapping CIs).")
    else:
        print("\nNo inversion in the loaded models.")

    # ---- 3. fusion vs best single, per model -----------------------------
    print("\n" + "=" * 78)
    print("3. Fusion vs best single signal (5-fold, grouped by session)")
    print("=" * 78)
    print(f"{'model':<20}{'best single':>28}{'fused':>10}{'gain':>9}")
    fusion = {}
    for m in loaded:
        best_s = max(SIGNALS, key=lambda s: per_model[m["name"]][s]["auc"])
        best_a = per_model[m["name"]][best_s]["auc"]
        oof = fused_oof(m["X"], m["y"], m["sess"], args.seed)
        fa = auc(oof[m["y"] == 1], oof[m["y"] == 0], rng)
        fusion[m["name"]] = {"best_signal": best_s, "best_auc": best_a,
                             "fused_auc": fa, "gain": fa - best_a}
        print(f"{m['name']:<20}{best_s + f' ({best_a:.3f})':>28}{fa:>10.3f}{fa - best_a:>+9.3f}")

    # ---- 4. cross-model transfer, raw vs rank-normalized -----------------
    print("\n" + "=" * 78)
    print("4. Cross-model transfer: fit on row, score column")
    print("=" * 78)
    ranked = {m["name"]: rank_normalize(m["X"]) for m in loaded}
    transfer = {}
    for scheme, getX in (("raw", lambda m: m["X"]), ("rank-normalized", lambda m: ranked[m["name"]])):
        print(f"\n[{scheme}]")
        print(f"{'fit \\ score':<20}" + "".join(
            f"{m['name'].replace('whisper-',''):>14}" for m in loaded))
        transfer[scheme] = {}
        for src in loaded:
            pipe = fit_full(getX(src), src["y"], args.seed)
            cells, row = "", {}
            for tgt in loaded:
                if tgt["name"] == src["name"]:
                    sc = fused_oof(getX(tgt), tgt["y"], tgt["sess"], args.seed)
                    tag = "*"
                else:
                    sc = pipe.predict_proba(getX(tgt))[:, 1]
                    tag = " "
                a = auc(sc[tgt["y"] == 1], sc[tgt["y"] == 0], rng)
                row[tgt["name"]] = a
                cells += f"{a:>13.3f}{tag}"
            transfer[scheme][src["name"]] = row
            print(f"{src['name']:<20}{cells}")
        off = [v for s, r in transfer[scheme].items() for t, v in r.items() if s != t]
        print(f"  mean off-diagonal (true transfer): {np.mean(off):.3f}")
        transfer[scheme]["_mean_off_diagonal"] = float(np.mean(off))
    print("\n* = same-model, cross-validated (not transfer); shown for reference only.")
    d_raw = transfer["raw"]["_mean_off_diagonal"]
    d_rank = transfer["rank-normalized"]["_mean_off_diagonal"]
    print(f"\nRank normalization changes mean transfer AUC by {d_rank - d_raw:+.3f} "
          f"({d_raw:.3f} -> {d_rank:.3f}).")

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"cross_model_{ts}.json"
    out.write_text(json.dumps({
        "models": [{"name": m["name"], "params": m["params"],
                    "n_sessions": len(set(m["sess"].tolist())),
                    "n_words": int(len(m["y"])), "n_errors": int(m["y"].sum()),
                    "error_rate": float(m["y"].mean())} for m in loaded],
        "auc_by_model": per_model,
        "inversion": inversions,
        "fusion_vs_best_single": fusion,
        "transfer": transfer,
        "n_bootstrap": args.boot, "seed": args.seed,
    }, indent=2))
    print(f"\nWritten: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
