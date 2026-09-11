"""exp26: session-adaptive detection of WORD TYPES the ASR systematically fails.

The idea, and where it came from
--------------------------------
exp25 measured, at every model scale, that same-word-type consistency out-lifts
temporal adjacency as a predictor of error (2.79>2.30 on tiny, ... 12.07>11.15
on large-v3). When Whisper fails on a word type it fails on it CONSISTENTLY
within a session. That is the behaviour of rare domain terminology -- and it is
exactly what SUGD was built to find, by a less direct route.

So: stop detecting failed WORDS and detect failed TYPES. Rank the word types in
a session by how likely the ASR is to be getting that type wrong, and the top-k
IS a glossary -- session-adaptive, label-free, no LLM, no oracle. exp23's
oracle glossary is built from gold error labels and establishes a ceiling; this
is the deployable thing that ceiling was measuring.

What is tested here
-------------------
1. Type-level detection AUC: can we rank the types this session gets wrong?
2. **Against trivial baselines.** Rare words fail more, so `rarity` alone is
   the competitor to beat -- exp18/exp19/exp24 all established that a model
   which merely matches a frequency prior has detected nothing. A gain that
   does not survive a PAIRED CI against rarity is not a result.
3. Precision/recall @ k for the same budgets exp23 sweeps (1,3,6,12,25), so
   the output is directly comparable to the oracle ceiling.
4. On large-v3, head-to-head against SUGD's actual proposed candidates.

CPU-only. Consumes exp18's extracted signals.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "experiments/exp25_graph_error_detection"))
from graph_detect import (  # noqa: E402
    MODELS, SIGNALS, _norm, auc, cv_auc, graph_features, load_sessions,
)

OUT_DIR = REPO_ROOT / "experiments/exp26_type_failure_detection/results"
BUDGETS = [1, 3, 6, 12, 25]


def paired_ci(sa, sb, y, groups, rng, n_boot):
    """Paired bootstrap CI on AUC(b) - AUC(a), resampling sessions."""
    uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    d = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        ii = np.concatenate([idx[g] for g in pick])
        yy = y[ii]
        if yy.sum() < 3 or (1 - yy).sum() < 3:
            continue
        d.append(auc(sb[ii][yy == 1], sb[ii][yy == 0], rng, 20000)
                 - auc(sa[ii][yy == 1], sa[ii][yy == 0], rng, 20000))
    if not d:
        return float("nan"), float("nan"), float("nan")
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(np.mean(d)), float(lo), float(hi)


def prec_recall_at_k(per_sess, score_key):
    """Mean-over-sessions precision@k and recall@k for each budget."""
    out = {}
    for k in BUDGETS:
        ps, rs = [], []
        for s in per_sess:
            order = np.argsort(-s[score_key])
            top = order[:k]
            n_pos = s["y"].sum()
            if n_pos == 0:
                continue
            ps.append(s["y"][top].sum() / min(k, len(top)))
            rs.append(s["y"][top].sum() / n_pos)
        out[k] = {"precision": float(np.mean(ps)) if ps else float("nan"),
                  "recall": float(np.mean(rs)) if rs else float("nan"),
                  "n_sessions": len(ps)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    report = []
    for name, params, glob in MODELS:
        sessions = load_sessions(glob)
        if len(sessions) < 100:
            print(f"[skip] {name}: {len(sessions)} sessions")
            continue

        # ---- word-level detector, out-of-fold (the scores we aggregate) ----
        y_w = np.concatenate([s["y"] for s in sessions])
        g_w = np.concatenate([np.full(len(s["y"]), s["sid"]) for s in sessions])
        Xw = np.vstack([s["X"] for s in sessions])
        Xg = np.vstack([graph_features(s) for s in sessions])
        _, _, _, oof = cv_auc(np.hstack([Xw, Xg]), y_w, g_w, rng, args.seed, 1)

        # corpus document frequency over sessions, for the rarity baseline
        df = Counter()
        for s in sessions:
            df.update(set(s["types"]))
        N = len(sessions)

        # ---- aggregate words -> types, per session -------------------------
        per_sess, pos = [], 0
        for s in sessions:
            n = len(s["y"])
            o = oof[pos:pos + n]
            pos += n
            by_type = defaultdict(list)
            for i, t in enumerate(s["types"]):
                by_type[t].append(i)
            types = sorted(by_type)
            per_sess.append({
                "sid": s["sid"], "types": types,
                # a type counts as failed if ANY instance of it is wrong --
                # that is what matters for putting it in a glossary
                "y": np.array([int(s["y"][by_type[t]].any()) for t in types]),
                "detector": np.array([o[by_type[t]].max() for t in types]),
                "rarity": np.array([-np.log((df[t] + 1) / (N + 1)) for t in types]),
                "sess_freq": np.array([float(len(by_type[t])) for t in types]),
                "length": np.array([float(len(t)) for t in types]),
            })

        y = np.concatenate([s["y"] for s in per_sess])
        groups = np.concatenate([np.full(len(s["y"]), s["sid"]) for s in per_sess])
        cols = {k: np.concatenate([s[k] for s in per_sess])
                for k in ("detector", "rarity", "sess_freq", "length")}

        print("=" * 78)
        print(f"{name} ({params})  {len(per_sess)} sessions, {len(y)} word types, "
              f"{y.mean()*100:.1f}% of types have >=1 error")
        print("=" * 78)
        aucs = {}
        for k, v in cols.items():
            aucs[k] = auc(v[y == 1], v[y == 0], rng)
            tag = "  <- TRIVIAL BASELINE" if k != "detector" else ""
            print(f"  {k:<12}{aucs[k]:>8.4f}{tag}")

        best_triv = max((k for k in cols if k != "detector"), key=lambda k: aucs[k])
        gain, glo, ghi = paired_ci(cols[best_triv], cols["detector"], y, groups,
                                   rng, args.boot)
        beats = glo > 0
        print(f"\n  detector vs best trivial ({best_triv}): "
              f"{gain:+.4f} [{glo:+.4f}, {ghi:+.4f}]  "
              f"{'BEATS BASELINE' if beats else 'does NOT beat baseline'}")

        pk_det = prec_recall_at_k(per_sess, "detector")
        pk_rar = prec_recall_at_k(per_sess, "rarity")
        print(f"\n  {'k':>4}{'prec@k (detector)':>20}{'prec@k (rarity)':>18}"
              f"{'recall@k (det)':>16}")
        for k in BUDGETS:
            print(f"  {k:>4}{pk_det[k]['precision']:>20.3f}"
                  f"{pk_rar[k]['precision']:>18.3f}{pk_det[k]['recall']:>16.3f}")
        base_rate = y.mean()
        print(f"  (random-choice precision would be {base_rate:.3f})")

        report.append({
            "model": name, "params": params, "n_sessions": len(per_sess),
            "n_types": int(len(y)), "type_error_rate": float(base_rate),
            "auc": aucs, "best_trivial": best_triv,
            "gain_over_trivial": gain, "gain_ci": [glo, ghi],
            "beats_trivial": bool(beats),
            "precision_recall_at_k": {"detector": pk_det, "rarity": pk_rar},
        })
        print()

    # ---- head-to-head with SUGD's real candidates, on large-v3 -----------
    sugd_dir = REPO_ROOT / "data/glossaries/discovered/sugd"
    lv = next((r for r in report if r["model"] == "whisper-large-v3"), None)
    if lv and sugd_dir.exists():
        sessions = load_sessions(".checkpoint_signals_shard*of*.json")
        failed = {}
        for s in sessions:
            bt = defaultdict(list)
            for i, t in enumerate(s["types"]):
                bt[t].append(i)
            failed[s["sid"]] = {t for t, ii in bt.items() if s["y"][ii].any()}
        precs, ns = [], []
        for f in sorted(sugd_dir.glob("*.json")):
            sid = f.stem
            if sid not in failed:
                continue
            cands = [_norm(c.get("word") or c.get("term") or "")
                     for c in json.loads(f.read_text())["candidates"]][:6]
            cands = [c for c in cands if c]
            if not cands:
                continue
            precs.append(sum(c in failed[sid] for c in cands) / len(cands))
            ns.append(len(cands))
        if precs:
            print("=" * 78)
            print("Head-to-head on whisper-large-v3, top-6 candidates")
            print("=" * 78)
            det6 = lv["precision_recall_at_k"]["detector"][6]["precision"]
            print(f"  SUGD (thesis method)      precision@6: {np.mean(precs):.3f} "
                  f"({len(precs)} sessions)")
            print(f"  exp26 type detector       precision@6: {det6:.3f}")
            print(f"  difference: {det6 - np.mean(precs):+.3f}")
            lv["sugd_precision_at_6"] = float(np.mean(precs))
            lv["sugd_n_sessions"] = len(precs)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = OUT_DIR / f"type_detection_{ts}.json"
    out.write_text(json.dumps({"models": report, "budgets": BUDGETS,
                               "seed": args.seed, "n_bootstrap": args.boot}, indent=2))
    print(f"\nWritten: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
