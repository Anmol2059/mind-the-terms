"""exp23 analysis: aggregate the oracle-glossary prompt-budget sweep.

Answers, in order, the three questions that decide whether a budget-selection
architecture is worth building at all:

1. **Is there any operating point where injection helps?**  Pooled recall per
   budget with session-cluster bootstrap CIs, and a paired test of each budget
   against k=0 on the same sessions. If no budget beats k=0, the answer is no
   and nothing downstream matters.

2. **Is the damage crowding or collapse?**  Collapse rate per budget, and
   recall recomputed with collapsed decodes excluded. If the curve is flat once
   collapses are removed, the story is "prompting sporadically breaks the
   decoder", not "long prompts gradually crowd out audio" -- a different
   problem with a different fix.

3. **Is the optimal budget session-dependent?**  This is the one that decides
   whether an architecture exists. If every session peaks at the same k, a
   global constant is the whole solution and there is nothing to select. The
   gap between per-session-oracle budget and best-global budget is the ceiling
   on what ANY selector could ever recover -- if that gap is small, a selector
   is not worth building no matter how good it is.

Everything here is oracle: the glossary is built from gold error labels. These
are ceilings, not deployable results, and must be reported as such.

CPU-only. Consumes the JSONs written by run.py; safe to run on partial output.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"


def load(model_filter: str | None) -> dict[tuple[str, str], list[dict]]:
    """-> {(model, glossary): merged records}, newest file wins per session."""
    out: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for p in sorted(RESULTS.glob("headroom_*.json")):
        d = json.loads(p.read_text())
        if model_filter and model_filter not in d["model"]:
            continue
        key = (d["model"], d.get("glossary", "unspecified"))
        for r in d["records"]:
            out[key][r["source_text_id"]] = r
    return {k: list(v.values()) for k, v in out.items()}


def pooled(recs, budget, exclude_collapsed=False):
    h = t = 0
    for r in recs:
        b = r["budgets"].get(str(budget))
        if b is None or (exclude_collapsed and b["collapsed"]):
            continue
        h += b["hits"]; t += b["total"]
    return (h / t if t else float("nan")), h, t


def boot_ci(recs, budget, rng, n_boot, exclude_collapsed=False):
    """Session-cluster bootstrap: resample SESSIONS, not term occurrences.

    Term occurrences within a session share a speaker, an audio condition and
    one decode, so a per-occurrence bootstrap would badly understate the CI.
    """
    vals = []
    n = len(recs)
    for _ in range(n_boot):
        pick = rng.integers(0, n, n)
        h = t = 0
        for i in pick:
            b = recs[i]["budgets"].get(str(budget))
            if b is None or (exclude_collapsed and b["collapsed"]):
                continue
            h += b["hits"]; t += b["total"]
        if t:
            vals.append(h / t)
    if not vals:
        return float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def paired_p(recs, budget, base, rng, n_boot):
    """Two-sided paired bootstrap of pooled recall difference vs the baseline
    budget, resampling sessions. Sessions missing either arm are dropped."""
    usable = [r for r in recs
              if str(budget) in r["budgets"] and str(base) in r["budgets"]]
    if not usable:
        return float("nan"), float("nan")

    def diff(idx):
        h1 = t1 = h0 = t0 = 0
        for i in idx:
            a = usable[i]["budgets"][str(budget)]; b = usable[i]["budgets"][str(base)]
            h1 += a["hits"]; t1 += a["total"]; h0 += b["hits"]; t0 += b["total"]
        if not t1 or not t0:
            return None
        return h1 / t1 - h0 / t0

    obs = diff(range(len(usable)))
    if obs is None:
        return float("nan"), float("nan")
    n = len(usable)
    boots = [d for d in (diff(rng.integers(0, n, n)) for _ in range(n_boot)) if d is not None]
    if not boots:
        return obs, float("nan")
    boots = np.array(boots)
    # p for H0: true difference is 0, from the centred bootstrap distribution
    centred = boots - boots.mean()
    p = float((np.abs(centred) >= abs(obs)).mean())
    return float(obs), p


def bh_fdr(ps: list[float], q: float = 0.05) -> list[bool]:
    """Benjamini-Hochberg, matching exp19's correction across this thesis."""
    idx = [i for i, p in enumerate(ps) if p == p]
    order = sorted(idx, key=lambda i: ps[i])
    m, keep, thresh = len(order), [False] * len(ps), 0
    for rank, i in enumerate(order, 1):
        if ps[i] <= q * rank / m:
            thresh = rank
    for rank, i in enumerate(order, 1):
        if rank <= thresh:
            keep[i] = True
    return keep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="substring filter, e.g. 'small'")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    groups = load(args.model)
    if not groups:
        print(f"No exp23 results in {RESULTS}")
        return 1

    rng = np.random.default_rng(args.seed)
    report = []
    for (model, gloss), recs in groups.items():
        budgets = sorted({int(k) for r in recs for k in r["budgets"]})
        base = budgets[0]
        print("=" * 78)
        print(f"{model}  /  glossary={gloss}  /  {len(recs)} sessions")
        print("=" * 78)

        # --- 1. recall per budget, with and without collapsed decodes -----
        print(f"{'k':>4}{'recall':>9}{'95% CI':>18}{'hits/total':>14}"
              f"{'collapse%':>11}{'recall|ok':>11}{'d vs k=0':>10}{'p':>8}")
        rows, ps = [], []
        for k in budgets:
            r_all, h, t = pooled(recs, k)
            lo, hi = boot_ci(recs, k, rng, args.boot)
            n_c = sum(1 for r in recs
                      if str(k) in r["budgets"] and r["budgets"][str(k)]["collapsed"])
            n_seen = sum(1 for r in recs if str(k) in r["budgets"])
            c_rate = n_c / n_seen if n_seen else float("nan")
            r_ok, _, _ = pooled(recs, k, exclude_collapsed=True)
            d, p = (0.0, float("nan")) if k == base else paired_p(recs, k, base, rng, args.boot)
            ps.append(p)
            rows.append({"budget": k, "recall": r_all, "ci_low": lo, "ci_high": hi,
                         "hits": h, "total": t, "collapse_rate": c_rate,
                         "n_collapsed": n_c, "n_sessions": n_seen,
                         "recall_excluding_collapsed": r_ok,
                         "delta_vs_baseline": d, "p_paired": p})
            print(f"{k:>4}{r_all:>9.4f}   [{lo:.4f},{hi:.4f}]{f'{h}/{t}':>14}"
                  f"{c_rate*100:>10.1f}%{r_ok:>11.4f}{d:>+10.4f}"
                  f"{'' if p != p else f'{p:>8.4f}'}")

        keep = bh_fdr(ps)
        sig = [rows[i]["budget"] for i in range(len(rows)) if keep[i]]
        for i, r in enumerate(rows):
            r["significant_after_fdr"] = bool(keep[i])
        print(f"\nBudgets differing from k={base} after BH-FDR (q=0.05): "
              f"{sig if sig else 'NONE'}")

        # --- 2. shape of the curve ---------------------------------------
        best = max(rows, key=lambda r: r["recall"] if r["recall"] == r["recall"] else -1)
        after = [r for r in rows if r["budget"] > best["budget"]]
        declines = bool(after) and after[-1]["recall"] < best["recall"]
        rises = best["budget"] > base and best["recall"] > rows[0]["recall"]
        shape = ("inverted-U" if rises and declines else
                 "monotone increasing" if rises and not declines else
                 "monotone decreasing" if not rises and declines else "flat/unclear")
        print(f"Curve shape: {shape}  (peak at k={best['budget']}, "
              f"recall {best['recall']:.4f} vs {rows[0]['recall']:.4f} at k={base})")
        peak_beats_base = best["budget"] != base and best["significant_after_fdr"]
        print(f"Peak beats k=0 after FDR: {'YES' if peak_beats_base else 'NO'}"
              f"{'  <-- injection has a usable operating point' if peak_beats_base else ''}")

        # --- 3. is the optimum session-dependent? ------------------------
        # This is the architecture question. Per-session oracle budget is the
        # ceiling on any selector; best global budget is the free baseline.
        per_sess_best, glob_h, glob_t = defaultdict(int), 0, 0
        oh = ot = 0
        for r in recs:
            avail = [(int(k), v) for k, v in r["budgets"].items() if v["total"]]
            if not avail:
                continue
            k_star, v = max(avail, key=lambda kv: kv[1]["hits"] / kv[1]["total"])
            per_sess_best[k_star] += 1
            oh += v["hits"]; ot += v["total"]
        best_global = max(rows, key=lambda r: r["recall"] if r["recall"] == r["recall"] else -1)
        oracle_sel = oh / ot if ot else float("nan")
        gap = oracle_sel - best_global["recall"]
        print(f"\nPer-session oracle budget distribution: "
              f"{dict(sorted(per_sess_best.items()))}")
        print(f"  best GLOBAL budget      k={best_global['budget']}: {best_global['recall']:.4f}")
        print(f"  per-session ORACLE budget       : {oracle_sel:.4f}")
        print(f"  selector headroom (ceiling)     : {gap:+.4f}")
        print("  ^ ceiling on ANY budget selector. Small => a global constant is")
        print("    the whole solution and no selection architecture is justified.\n")

        report.append({"model": model, "glossary": gloss, "n_sessions": len(recs),
                       "budgets": rows, "curve_shape": shape,
                       "peak_budget": best["budget"],
                       "peak_beats_baseline_after_fdr": peak_beats_base,
                       "per_session_oracle_budget_counts": dict(per_sess_best),
                       "best_global_recall": best_global["recall"],
                       "best_global_budget": best_global["budget"],
                       "per_session_oracle_recall": oracle_sel,
                       "selector_headroom": gap})

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = RESULTS / f"analysis_{ts}.json"
    out.write_text(json.dumps({"conditions": report, "n_bootstrap": args.boot,
                               "seed": args.seed}, indent=2))
    print(f"Written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
