"""exp24 PRE-TEST: is the interpreter's rendition decision predictable at all?

The motivating measurement
--------------------------
Interpreter output is ~94.5% of source length -- near parity, so this is NOT
compression by volume. Yet only ~59% of the cascade's content words appear
anywhere in the interpreter reference. So roughly 40% of content words have no
lexical counterpart at equal output length: the interpreter is RE-EXPRESSING,
not dropping. Every metric in this thesis currently charges that entire 40% to
the system.

The proposed architecture is a rendition-policy layer: predict, per source
span, what a professional interpreter will do with it, treat that as an
explicit latent variable, and both (a) score conditioned on it and (b) use it
to decide when terminology support is worth surfacing.

This script is the CHEAP PRE-TEST that decides whether that architecture may be
built. Four architectures in this repo were built without one and all failed.

Kill criterion, fixed BEFORE running
------------------------------------
    cross-validated AUC < 0.65  ->  the decision is not predictable from
    source-side features, no policy layer can exist, STOP.
    AUC > 0.75  ->  worth building.
    0.65-0.75   ->  weak; only proceed if the speech-rate effect below is
                    clean, since that is the mechanism the architecture claims.

AND, binding regardless of the above: the model must beat a TRIVIAL
lexical-prior baseline that models no interpreter decision at all (the
per-word-type empirical absence rate, estimated leave-session-out). exp18
and exp19 both established that discipline in this repo after trivial
baselines turned out to explain results that looked meaningful. A source-
feature model that only matches word frequency has not detected a decision.

What the label actually is (stated plainly)
-------------------------------------------
y = 1 iff a content word of the system's English output has NO exact lexical
match anywhere in the interpreter reference. That merges two things this
experiment cannot separate: genuine omission, and re-expression in other words.
It also inherits any MT error. The pre-test question is deliberately the weaker
one -- is the COMBINED label predictable at all -- because if it is not, the
finer three-way distinction certainly is not, and the architecture dies here
for a tenth of the cost.

Features are source-side only. The reference is used to build the label and is
never a feature; that would leak the answer.

CPU-only. No decoding, no GPU, no API.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

BASELINE = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
OUT_DIR = REPO_ROOT / "experiments/exp24_rendition_policy/results"

STOP = set("""the a an and or but of to in on at for with from by as is are was were be been being
it its this that these those he she they we you i not no yes do does did have has had will would
can could shall should may might must there their them his her our your my me us if then than so
very just also about into over under more most other such only own same too s t don now what which
who whom whose when where why how all any both each few nor own some out up down off again further
once here there they'll i'll we'll you'll it's that's don't""".split())

FEATS = ["word_length", "rarity", "is_capitalised", "rel_position", "utt_n_words",
         "speech_rate", "duration_sec", "repeat_count", "is_first_occurrence"]


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.casefold())
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def toks(s: str) -> list[str]:
    return re.findall(r"[a-z']+", _norm(s))


def raw_toks(s: str) -> list[str]:
    return re.findall(r"[A-Za-zÀ-ÿ']+", s)


def auc(pos, neg, rng, n: int = 200000) -> float:
    if len(pos) < 3 or len(neg) < 3:
        return float("nan")
    a, b = rng.choice(pos, n), rng.choice(neg, n)
    return float((a > b).mean() + 0.5 * (a == b).mean())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(l) for l in BASELINE.open()]
    print(f"{len(rows)} sessions\n")

    # corpus frequency over all system output, for the rarity feature
    freq = Counter(w for r in rows for w in toks(r["mt_output"]))
    N = sum(freq.values())

    X, y, sess, words = [], [], [], []
    for r in rows:
        out_raw = raw_toks(r["mt_output"])
        out = [_norm(w) for w in out_raw]
        ref = set(toks(r["reference_normalized"]))
        src_n = len(toks(r["source_normalized"]))
        dur = float(r.get("source_duration_sec") or 0.0)
        rate = src_n / dur if dur > 0 else float("nan")
        counts = Counter(out)
        seen: Counter = Counter()
        n_out = max(len(out), 1)
        for i, (w, wr) in enumerate(zip(out, out_raw)):
            seen[w] += 1
            if w in STOP or len(w) <= 3:
                continue
            X.append([
                float(len(w)),
                -math.log((freq[w] + 1) / N),
                float(wr[:1].isupper() and i > 0),   # sentence-initial caps are not proper nouns
                i / n_out,
                float(n_out),
                rate,
                dur,
                float(counts[w]),
                float(seen[w] == 1),
            ])
            y.append(0 if w in ref else 1)
            sess.append(r["source_text_id"])
            words.append(w)

    X = np.array(X); y = np.array(y); sess = np.array(sess)
    ok = ~np.isnan(X).any(axis=1)
    X, y, sess = X[ok], y[ok], sess[ok]
    words = [w for w, k in zip(words, ok) if k]
    print(f"{len(y)} content words over {len(set(sess))} sessions")
    print(f"absent from reference: {y.sum()} ({y.mean()*100:.1f}%)\n")

    rng = np.random.default_rng(args.seed)

    # ---- individual features -------------------------------------------
    print("=" * 70)
    print("Individual feature AUC (predicting 'absent from the reference')")
    print("=" * 70)
    indiv = {}
    for i, f in enumerate(FEATS):
        a = auc(X[y == 1, i], X[y == 0, i], rng)
        indiv[f] = a
        note = "  (inverted: informative with sign flipped)" if a < 0.45 else ""
        print(f"{f:<22}{a:>7.3f}{note}")

    # ---- combined, cross-validated by session ---------------------------
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(y))
    for tr, te in gkf.split(X, y, groups=sess):
        pipe = Pipeline([("sc", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                                    random_state=args.seed))])
        pipe.fit(X[tr], y[tr])
        oof[te] = pipe.predict_proba(X[te])[:, 1]
    comb = auc(oof[y == 1], oof[y == 0], rng)

    uniq = np.unique(sess)
    idx = {s: np.where(sess == s)[0] for s in uniq}
    boots = []
    for _ in range(args.boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        ii = np.concatenate([idx[s] for s in pick])
        yy, oo = y[ii], oof[ii]
        if yy.sum() < 3 or (1 - yy).sum() < 3:
            continue
        boots.append(auc(oo[yy == 1], oo[yy == 0], rng, n=20000))
    lo, hi = np.percentile(boots, [2.5, 97.5])

    perm = []
    for _ in range(500):
        yp = rng.permutation(y)
        perm.append(auc(oof[yp == 1], oof[yp == 0], rng, n=20000))
    p_perm = float((np.array(perm) >= comb).mean())

    print(f"\nCOMBINED (5-fold, grouped by session): {comb:.3f} [{lo:.3f}, {hi:.3f}]")
    print(f"  permutation p vs shuffled labels: {p_perm:.4f}")

    pipe = Pipeline([("sc", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                                random_state=args.seed))])
    pipe.fit(X, y)
    coefs = dict(zip(FEATS, pipe.named_steps["clf"].coef_[0].tolist()))
    print("\nStandardized coefficients (sign = direction of 'gets dropped'):")
    for k, v in sorted(coefs.items(), key=lambda kv: -abs(kv[1])):
        print(f"  {k:<22}{v:+.4f}")

    # ---- the mechanism the architecture claims: cognitive load ----------
    print("\n" + "=" * 70)
    print("Mechanism check: does omission rise with speaker speech rate?")
    print("=" * 70)
    rate_i = FEATS.index("speech_rate")
    per_sess_rate = {s: X[idx[s][0], rate_i] for s in uniq}
    qs = np.percentile(list(per_sess_rate.values()), [25, 50, 75])
    print(f"{'speech-rate quartile':<26}{'sessions':>10}{'words':>9}{'absent%':>10}")
    quart = []
    for qi, (lo_q, hi_q, lbl) in enumerate([
            (-np.inf, qs[0], "Q1 slowest"), (qs[0], qs[1], "Q2"),
            (qs[1], qs[2], "Q3"), (qs[2], np.inf, "Q4 fastest")]):
        ss = [s for s in uniq if lo_q < per_sess_rate[s] <= hi_q]
        ii = np.concatenate([idx[s] for s in ss]) if ss else np.array([], int)
        if not len(ii):
            continue
        rate_pct = y[ii].mean() * 100
        quart.append({"quartile": lbl, "n_sessions": len(ss), "n_words": int(len(ii)),
                      "absent_pct": float(rate_pct),
                      "mean_speech_rate": float(np.mean([per_sess_rate[s] for s in ss]))})
        print(f"{lbl:<26}{len(ss):>10}{len(ii):>9}{rate_pct:>9.1f}%")
    monotone = all(quart[i]["absent_pct"] <= quart[i + 1]["absent_pct"]
                   for i in range(len(quart) - 1))
    print(f"\nMonotone increasing with speech rate: {'YES' if monotone else 'NO'}")

    # ---- trivial lexical-prior baseline (the binding control) -----------
    print("\n" + "=" * 70)
    print("Trivial baseline: per-word-type absence rate, leave-session-out")
    print("=" * 70)
    tot_c, miss_c = Counter(), Counter()
    by_sess: dict[str, list[int]] = {}
    for w, lab, s_ in zip(words, y.tolist(), sess.tolist()):
        tot_c[w] += 1
        miss_c[w] += lab
        by_sess.setdefault(s_, []).append(0)
    glob = sum(miss_c.values()) / max(sum(tot_c.values()), 1)
    loc_t: dict[str, Counter] = {}
    loc_m: dict[str, Counter] = {}
    for w, lab, s_ in zip(words, y.tolist(), sess.tolist()):
        loc_t.setdefault(s_, Counter())[w] += 1
        loc_m.setdefault(s_, Counter())[w] += lab
    prior = np.array([
        ((miss_c[w] - loc_m[s_][w]) + 5 * glob) / ((tot_c[w] - loc_t[s_][w]) + 5)
        for w, s_ in zip(words, sess.tolist())])
    base_auc = auc(prior[y == 1], prior[y == 0], rng)
    bb = []
    for _ in range(args.boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        ii = np.concatenate([idx[s] for s in pick])
        yy, pp = y[ii], prior[ii]
        if yy.sum() < 3 or (1 - yy).sum() < 3:
            continue
        bb.append(auc(pp[yy == 1], pp[yy == 0], rng, n=20000))
    blo, bhi = np.percentile(bb, [2.5, 97.5])
    print(f"  trivial lexical prior : {base_auc:.3f} [{blo:.3f}, {bhi:.3f}]")
    print(f"  source-feature model  : {comb:.3f} [{lo:.3f}, {hi:.3f}]")
    print(f"  gain from modeling the decision: {comb - base_auc:+.3f}")
    beats_trivial = lo > bhi

    # ---- verdict --------------------------------------------------------
    print("\n" + "=" * 70)
    if not beats_trivial:
        verdict = ("STOP -- the source-feature model does not beat a trivial lexical "
                   "prior; the predictability is word frequency, not a rendition decision")
    elif comb < 0.65:
        verdict = "STOP -- rendition decisions are not predictable from source features"
    elif comb > 0.75:
        verdict = "BUILD -- decisions are predictable; the policy layer has a basis"
    else:
        verdict = "WEAK -- proceed only if the speech-rate mechanism is clean"
    print(f"VERDICT: {verdict}")
    print("  (pre-registered: <0.65 stop, >0.75 build, AND must beat the trivial baseline)")
    print("=" * 70)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = OUT_DIR / f"pretest_{ts}.json"
    out.write_text(json.dumps({
        "n_words": int(len(y)), "n_sessions": len(uniq),
        "absent_rate": float(y.mean()),
        "individual_auc": indiv, "combined_auc": comb,
        "combined_ci": [float(lo), float(hi)], "permutation_p": p_perm,
        "coefficients": coefs, "speech_rate_quartiles": quart,
        "monotone_in_speech_rate": bool(monotone),
        "trivial_baseline_auc": base_auc,
        "trivial_baseline_ci": [float(blo), float(bhi)],
        "gain_over_trivial": comb - base_auc,
        "beats_trivial_baseline": bool(beats_trivial),
        "verdict": verdict,
    }, indent=2))
    print(f"\nWritten: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
