"""exp18 (part 3): the statistical rigor a reviewer will demand of a
detection result, which a bare AUC table does not provide.

Six analyses, each answering a specific objection:

1. BOOTSTRAP CONFIDENCE INTERVALS -- exp18 reports point-estimate AUCs on
   580 errors. A reviewer wants uncertainty, and wants to know whether
   the gaps between signals are real or within noise. Session-level
   (cluster) bootstrap, because words within a session are not
   independent.

2. TRIVIAL BASELINES -- "decoder entropy detects errors at AUC 0.918" is
   only impressive if trivial word properties do not. Word length,
   corpus frequency, and capitalisation are free and must be beaten.
   This is the single most common reviewer demand of any detection paper.

3. OPERATING POINTS -- AUC is threshold-free and therefore says nothing
   about deployability. For glossary discovery what matters is: if we
   flag the top k% of words, what fraction of real errors do we catch,
   and how much precision do we pay? Reported as a proper
   recall-at-budget table.

4. CALIBRATION -- discrimination (AUC) and calibration are different
   properties. A detector can rank perfectly and still be badly
   calibrated. Expected Calibration Error over the CV-fitted combination.

5. PER-SESSION VARIANCE -- is AUC 0.918 a stable corpus-wide property or
   driven by a handful of sessions? Distribution of per-session AUC.

6. CONTENT-WORD SUBSET -- the decisive one for this thesis. A detector
   that only catches function-word errors is useless for GLOSSARY
   discovery, which cares about proper nouns and domain terms. AUC
   recomputed on content words only.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

RESULTS_DIR = REPO_ROOT / "experiments/exp18_word_error_detection/results"
SIGNALS = ["decoder_entropy", "neg_log_prob", "attention_entropy", "sample_disagreement"]

STOP_ES = set("""el la los las un una unos unas de del al a en y o u pero que como para por con sin
sobre entre desde hasta este esta estos estas ese esa eso aquel aquella su sus mi mis tu tus se lo le
les nos me te ti si no ya muy mas más también tanto todo toda todos todas otro otra otros otras
cuando donde quien cual cuyo cuyos es son era eran fue fueron ser estar está están hay he ha han
hemos había habían voy vamos va van tiene tienen tener puede pueden poder debe deben deber
señor señora señores señoras gracias buenos días bien pues así aquí allí ahora entonces
""".split())


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.casefold())
    return "".join(c for c in s if unicodedata.category(c) != "Mn").strip(".,;:!?¿¡\"'()")


def is_label_noise(w: str) -> bool:
    n = _norm(w)
    return bool(re.fullmatch(r"[\d.,%]+", n)) or len(n) <= 4


def auc(pos, neg, rng, n=200000):
    pos = np.asarray(pos); neg = np.asarray(neg)
    if len(pos) < 3 or len(neg) < 3:
        return float("nan")
    a = rng.choice(pos, n); b = rng.choice(neg, n)
    return float((a > b).mean() + 0.5 * (a == b).mean())


def main() -> int:
    paths = sorted(RESULTS_DIR.glob("signals_2*.json")) or \
            [p for p in RESULTS_DIR.glob(".checkpoint_signals_shard*.json") if "whisper" not in p.name]
    recs, seen = [], set()
    for p in paths:
        raw = json.loads(p.read_text())
        for r in (raw["records"] if isinstance(raw, dict) else raw):
            if r["source_text_id"] in seen:
                continue
            seen.add(r["source_text_id"]); recs.append(r)
    print(f"Loaded {len(recs)} sessions (whisper-large-v3)\n")

    # corpus frequency over all decoded words, for the trivial-baseline check
    freq = Counter(_norm(w["word"]) for r in recs for w in r["words"])

    rows, y, sess, words = [], [], [], []
    for r in recs:
        for w in r["words"]:
            if is_label_noise(w["word"]):
                continue
            if any(s not in w for s in SIGNALS):
                continue
            n = _norm(w["word"])
            rows.append([float(w[s]) for s in SIGNALS] + [
                float(len(n)),                       # word length
                float(-np.log(freq[n] + 1)),         # rarity (higher = rarer)
                float(w["word"][:1].isupper()),      # capitalised
            ])
            y.append(0 if w["correct"] else 1)
            sess.append(r["source_text_id"])
            words.append(w["word"])
    X = np.array(rows); y = np.array(y); sess = np.array(sess)
    FEATS = SIGNALS + ["word_length", "rarity", "is_capitalised"]
    print(f"{len(y)} words, {y.sum()} errors ({y.mean()*100:.2f}%)\n")

    rng = np.random.default_rng(0)
    out = {"n_words": int(len(y)), "n_errors": int(y.sum()), "n_sessions": len(recs)}

    # ---- 1 + 2: AUC with session-cluster bootstrap CI, signals AND trivial baselines
    print("=" * 78)
    print("1+2. AUC with 95% CI (session-level cluster bootstrap), vs TRIVIAL BASELINES")
    print("=" * 78)
    uniq = np.unique(sess)
    idx_by_sess = {s: np.where(sess == s)[0] for s in uniq}
    print(f"{'feature':<22}{'AUC':>8}{'95% CI':>20}")
    aucs = {}
    for i, f in enumerate(FEATS):
        point = auc(X[y == 1, i], X[y == 0, i], rng)
        boots = []
        for _ in range(300):
            pick = rng.choice(uniq, len(uniq), replace=True)
            ii = np.concatenate([idx_by_sess[s] for s in pick])
            yy = y[ii]; xx = X[ii, i]
            if yy.sum() < 3 or (1 - yy).sum() < 3:
                continue
            boots.append(auc(xx[yy == 1], xx[yy == 0], rng, n=20000))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        aucs[f] = {"auc": point, "ci_low": float(lo), "ci_high": float(hi)}
        tag = "  <- TRIVIAL BASELINE" if f in ("word_length", "rarity", "is_capitalised") else ""
        print(f"{f:<22}{point:>8.3f}   [{lo:.3f}, {hi:.3f}]{tag}")
    out["auc_with_ci"] = aucs

    best_signal = max(SIGNALS, key=lambda f: aucs[f]["auc"])
    best_trivial = max(["word_length", "rarity", "is_capitalised"], key=lambda f: aucs[f]["auc"])
    print(f"\n  best learned signal : {best_signal} = {aucs[best_signal]['auc']:.3f}")
    print(f"  best trivial baseline: {best_trivial} = {aucs[best_trivial]['auc']:.3f}")
    print(f"  margin over trivial  : {aucs[best_signal]['auc'] - aucs[best_trivial]['auc']:+.3f}")

    # ---- 3: operating points
    print("\n" + "=" * 78)
    print("3. OPERATING POINTS -- flag the top k% of words by decoder_entropy")
    print("=" * 78)
    di = FEATS.index("decoder_entropy")
    order = np.argsort(-X[:, di])
    print(f"{'budget':>8}{'flagged':>10}{'errors caught':>16}{'recall':>9}{'precision':>11}")
    ops = []
    for k in (0.01, 0.02, 0.05, 0.10, 0.20):
        n_flag = int(len(y) * k)
        sel = order[:n_flag]
        caught = int(y[sel].sum())
        rec = caught / y.sum(); prec = caught / max(n_flag, 1)
        ops.append({"budget": k, "n_flagged": n_flag, "caught": caught,
                    "recall": rec, "precision": prec})
        print(f"{k*100:>7.0f}%{n_flag:>10}{caught:>16}{rec:>9.3f}{prec:>11.3f}")
    out["operating_points"] = ops

    # ---- 4: calibration of the CV-fitted combination
    print("\n" + "=" * 78)
    print("4. CALIBRATION (Expected Calibration Error of the CV combination)")
    print("=" * 78)
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    Xs = X[:, :len(SIGNALS)]
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(Xs, y, groups=sess):
        pipe = Pipeline([("sc", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=2000, random_state=0))])
        pipe.fit(Xs[tr], y[tr]); oof[te] = pipe.predict_proba(Xs[te])[:, 1]
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    print(f"{'bin':>12}{'n':>8}{'pred':>9}{'actual':>9}")
    for b in range(10):
        m = (oof >= bins[b]) & (oof < bins[b + 1])
        if m.sum() == 0:
            continue
        conf = oof[m].mean(); acc = y[m].mean()
        ece += m.sum() / len(y) * abs(conf - acc)
        print(f"  [{bins[b]:.1f},{bins[b+1]:.1f}){m.sum():>8}{conf:>9.3f}{acc:>9.3f}")
    print(f"\n  Expected Calibration Error = {ece:.4f}  (0 = perfect)")
    out["ece"] = float(ece)

    # ---- 5: per-session variance
    print("\n" + "=" * 78)
    print("5. PER-SESSION AUC DISTRIBUTION (is the result corpus-wide or a few sessions?)")
    print("=" * 78)
    per = []
    for s in uniq:
        ii = idx_by_sess[s]
        yy = y[ii]
        if yy.sum() < 3 or (1 - yy).sum() < 3:
            continue
        per.append(auc(X[ii][yy == 1, di], X[ii][yy == 0, di], rng, n=20000))
    per = np.array(per)
    print(f"  sessions with >=3 errors: {len(per)}/{len(uniq)}")
    print(f"  per-session AUC: median={np.median(per):.3f}  IQR=[{np.percentile(per,25):.3f}, {np.percentile(per,75):.3f}]")
    print(f"  fraction of sessions with AUC > 0.5: {(per>0.5).mean()*100:.0f}%")
    out["per_session_auc"] = {"n": len(per), "median": float(np.median(per)),
                             "q25": float(np.percentile(per, 25)), "q75": float(np.percentile(per, 75)),
                             "frac_above_chance": float((per > 0.5).mean())}

    # ---- 6: content words only -- the decisive test for glossary discovery
    print("\n" + "=" * 78)
    print("6. CONTENT WORDS ONLY (function words excluded) -- what glossary discovery needs")
    print("=" * 78)
    content = np.array([_norm(w) not in STOP_ES for w in words])
    yc = y[content]; Xc = X[content]
    print(f"  {content.sum()} content words ({yc.sum()} errors, {yc.mean()*100:.2f}%)")
    print(f"  {(~content).sum()} function words ({y[~content].sum()} errors, {y[~content].mean()*100:.2f}%)")
    print(f"\n{'feature':<22}{'AUC all':>10}{'AUC content':>14}{'delta':>9}")
    content_aucs = {}
    for i, f in enumerate(FEATS):
        a_all = aucs[f]["auc"]
        a_c = auc(Xc[yc == 1, i], Xc[yc == 0, i], rng)
        content_aucs[f] = a_c
        print(f"{f:<22}{a_all:>10.3f}{a_c:>14.3f}{a_c-a_all:>+9.3f}")
    out["content_word_auc"] = content_aucs
    out["n_content_words"] = int(content.sum()); out["n_content_errors"] = int(yc.sum())

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    p = RESULTS_DIR / f"rigor_analysis_{ts}.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nWritten: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
