"""exp11 Stage B: train and honestly evaluate the MoE routing gate.

Reads the per-term labels+features produced by Stage A
(`measure_expert_deltas.py`) and fits `methods/routing/moe_gate.MoEGate`.

Evaluation design, and the one thing it must not do
-----------------------------------------------------
The gate is trained on measured per-term COMET-Kiwi deltas, and the terms
within a single session share that session's audio, its baseline decode,
and (per exp04's calibration) sometimes an entire session-level scoring
artifact. Splitting those terms across train and test would leak. All
cross-validation here is therefore **GroupKFold grouped by session**: a
session's terms are wholly in train or wholly in test, never split.

The headline metric is not accuracy
------------------------------------
Routing accuracy against the argmax label is reported, but it is the wrong
thing to optimize -- misrouting between two experts that perform almost
identically costs nothing, and misrouting on the one term where the
experts differ sharply costs everything. The metric that matters is
**realized mean delta**: for each term, the delta actually obtained by the
expert the policy chose. Every policy below is scored on the same held-out
terms, so they are directly comparable:

  oracle          -- always picks the best expert. Upper bound, not achievable.
  gate            -- learned classifier router (predicts the argmax label).
  gate_reg        -- learned regression router: predicts each expert's delta
                     and takes the argmax of the predictions. Uses label
                     magnitude rather than only ordering, which matters
                     because these measurements are noisy enough for the
                     argmax of three near-identical deltas to be essentially
                     random. See `RegressionGate`'s docstring.
  always_leave    -- inject nothing. Exactly 0.0 by construction, and a
                     genuinely competitive baseline given the negative
                     TermAcc point estimate that motivated LEAVE_ALONE.
  always_prompt   -- what the thesis's prompt-only condition does.
  always_logit    -- what the fixed-weight logit condition does.
  verify_first    -- the round-trip escalation rule, no learning at all.
  measured_tau    -- the existing dynamic policy's rule (route to logit iff
                     the measured delta_prompt > tau). NOT a fair peer: it
                     reads the measured label at inference time, so it pays
                     ~12 cascade decodes per session that the gate does not.
                     Reported as a reference point for what the expensive
                     measurement buys, explicitly labelled as such.

Cross-fitted gates, so Stage C's end-to-end number is honest too
-----------------------------------------------------------------
The grouped CV above gives an unbiased estimate of routing quality, but
Stage C scores the deployed pipeline on the same 126 sessions the gate was
trained on. Deploying a single model fitted to all of them would make that
end-to-end number optimistic -- the gate would have seen each session's own
labels before routing it.

So this script saves the **per-fold** models along with the session ids
each fold held out (`gate_folds.pkl`). Stage C routes every session with a
gate that never saw that session in training. That is standard
cross-fitting, it costs nothing extra, and it means the reported TermAcc
and COMET-Kiwi are out-of-sample for every session in the corpus.
`gate_model.pkl` (fitted on everything) is still written, but only for
coefficient inspection -- Stage C does not use it by default.

Whisper and NLLB are frozen. This script trains only the router.

Usage
-----
    python experiments/exp11_graph_moe/train_gate.py
    python experiments/exp11_graph_moe/train_gate.py --folds 5 --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from methods.routing.moe_gate import (  # noqa: E402
    FEATURE_NAMES, GATE_CLASSES, Expert, MoEGate, best_expert, expert_deltas,
    features_from_record, resolve_verify_first, train_gate, train_regression_gate,
)

RESULTS_DIR = REPO_ROOT / "experiments/exp11_graph_moe/results"


def load_records(paths: list[Path]) -> list[dict]:
    """Flatten Stage A output (final results and/or checkpoints) into term records."""
    out: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for p in paths:
        raw = json.loads(p.read_text())
        sessions = raw["sessions"] if isinstance(raw, dict) else raw
        for s in sessions:
            sid = s["source_text_id"]
            for t in s.get("terms", []):
                key = (sid, t["term"])
                if key in seen:
                    continue
                seen.add(key)
                r = dict(t)
                r["source_text_id"] = sid
                out.append(r)
    return out


def flag_artifact_sessions(records: list[dict], eps: float = 1e-9) -> set[str]:
    """Sessions where every term shares one identical delta -- a known artifact.

    exp04's tau/beta calibration documented this directly: on some (usually
    short) sessions the whole-session COMET-Kiwi score swings when ANY term
    is injected, so every candidate ends up tied to the same value. Those
    rows carry no per-term signal. Flagged, counted, and reported; the main
    analysis is run both with and without them rather than silently
    dropping them.
    """
    by_sid: dict[str, list[dict]] = {}
    for r in records:
        by_sid.setdefault(r["source_text_id"], []).append(r)
    bad = set()
    for sid, rs in by_sid.items():
        if len(rs) < 2:
            continue
        dp = [r["delta_prompt"] for r in rs]
        dl = [r["delta_logit"] for r in rs]
        if (max(dp) - min(dp) < eps) and (max(dl) - min(dl) < eps):
            bad.add(sid)
    return bad


def policy_choices(recs: list[dict], gate: MoEGate | None, feats: np.ndarray,
                   tau: float, gate_reg=None) -> dict[str, list[Expert]]:
    n = len(recs)
    choices = {
        "oracle": [best_expert(r) for r in recs],
        "always_leave": [Expert.LEAVE_ALONE] * n,
        "always_prompt": [Expert.PROMPT] * n,
        "always_logit": [Expert.LOGIT] * n,
        "verify_first": [resolve_verify_first(r) for r in recs],
        "measured_tau": [Expert.LOGIT if r["delta_prompt"] > tau else Expert.PROMPT for r in recs],
    }
    if gate is not None and n:
        choices["gate"] = gate.predict(feats)
    if gate_reg is not None and n:
        choices["gate_reg"] = gate_reg.predict(feats)
    return choices


def realized(recs: list[dict], choices: list[Expert]) -> float:
    d = [expert_deltas(r)[c] for r, c in zip(recs, choices)]
    return float(np.mean(d)) if d else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="*", type=Path, default=None,
                    help="Stage A JSON files. Default: every expert_deltas_*.json, else the checkpoints.")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tau", type=float, default=0.01, help="Existing dynamic policy's threshold, for the reference row.")
    ap.add_argument("--include-artifact-sessions", action="store_true")
    ap.add_argument("--ridge-alpha", type=float, default=10.0,
                    help="Ridge penalty for the regression router. Deliberately strong: labels are few and noisy.")
    args = ap.parse_args()

    paths = args.inputs or sorted(RESULTS_DIR.glob("expert_deltas_*.json"))
    if not paths:
        paths = sorted(RESULTS_DIR.glob(".checkpoint_expert_deltas_*.json"))
    if not paths:
        print(f"No Stage A output found in {RESULTS_DIR}. Run measure_expert_deltas.py first.")
        return 1
    print(f"Reading: {[p.name for p in paths]}")

    records = load_records(paths)
    artifact = flag_artifact_sessions(records)
    n_sessions_all = len({r["source_text_id"] for r in records})
    print(f"Loaded {len(records)} term records from {n_sessions_all} sessions; "
          f"{len(artifact)} flagged as session-level-artifact sessions")

    if not args.include_artifact_sessions:
        records = [r for r in records if r["source_text_id"] not in artifact]
        print(f"Excluding artifact sessions -> {len(records)} term records "
              f"from {len({r['source_text_id'] for r in records})} sessions")

    if len(records) < 20:
        print("Too few records to train or cross-validate meaningfully. Stopping.")
        return 1

    feats = np.stack([features_from_record(r) for r in records])
    labels = [best_expert(r) for r in records]
    groups = np.array([r["source_text_id"] for r in records])

    dist = Counter(l.value for l in labels)
    print(f"\nLabel distribution (best measured expert): {dict(dist)}")

    from sklearn.model_selection import GroupKFold

    n_groups = len(set(groups))
    folds = min(args.folds, n_groups)
    gkf = GroupKFold(n_splits=folds)

    policy_names = ["oracle", "gate", "gate_reg", "always_leave", "always_prompt",
                    "always_logit", "verify_first", "measured_tau"]
    fold_scores: dict[str, list[float]] = {p: [] for p in policy_names}
    fold_acc: list[float] = []
    gate_choice_counts: Counter = Counter()
    fold_models: list[dict] = []

    for k, (tr, te) in enumerate(gkf.split(feats, groups=groups)):
        tr_labels = [labels[i] for i in tr]
        if len(set(tr_labels)) < 2:
            print(f"  fold {k}: training split has a single class, skipping")
            continue
        gate = train_gate(feats[tr], tr_labels, seed=args.seed)
        gate_reg = train_regression_gate(feats[tr], [records[i] for i in tr], alpha=args.ridge_alpha)
        te_recs = [records[i] for i in te]
        ch = policy_choices(te_recs, gate, feats[te], args.tau, gate_reg=gate_reg)
        for p in policy_names:
            if p in ch:
                fold_scores[p].append(realized(te_recs, ch[p]))
        gate_choice_counts.update(c.value for c in ch["gate"])
        acc = float(np.mean([c == labels[i] for c, i in zip(ch["gate"], te)]))
        fold_acc.append(acc)
        fold_models.append({
            "fold": k,
            "reg_models": gate_reg.models,
            "model": gate.model,
            "classes": [c.value for c in gate.classes],
            "feature_names": gate.feature_names,
            "held_out_sessions": sorted({groups[i] for i in te}),
        })

    print(f"\nGrouped {folds}-fold CV (grouped by session, {n_groups} sessions):")
    print(f"  gate routing accuracy vs. argmax label: {np.mean(fold_acc):.4f} +/- {np.std(fold_acc):.4f}")
    print(f"  gate expert choices on held-out terms : {dict(gate_choice_counts)}")
    print(f"\n  {'policy':<16}{'realized mean delta':>22}{'std across folds':>20}")
    rows = {}
    for p in policy_names:
        if not fold_scores[p]:
            continue
        m, s = float(np.mean(fold_scores[p])), float(np.std(fold_scores[p]))
        rows[p] = {"mean": m, "std": s, "per_fold": fold_scores[p]}
        note = "  <- reads the measured label, pays ~12 decodes/session" if p == "measured_tau" else ""
        note = "  <- upper bound, not achievable" if p == "oracle" else note
        print(f"  {p:<16}{m:>+22.6f}{s:>20.6f}{note}")

    # Final model on all data, for inspection and for Stage C to reuse.
    final = train_gate(feats, labels, seed=args.seed)
    final_reg = train_regression_gate(feats, records, alpha=args.ridge_alpha)
    coefs = final.coefficients()
    reg_coefs = final_reg.coefficients()
    print("\nRegression-router coefficients (standardized scale):")
    for cls, cd in reg_coefs.items():
        top = sorted(cd.items(), key=lambda kv: -abs(kv[1]))[:5]
        print(f"  {cls:<14} " + ", ".join(f"{n}={v:+.5f}" for n, v in top))
    print("\nFinal-model coefficients (standardized scale, larger |value| = more influence):")
    for cls, cd in coefs.items():
        top = sorted(cd.items(), key=lambda kv: -abs(kv[1]))[:5]
        print(f"  {cls:<14} " + ", ".join(f"{n}={v:+.3f}" for n, v in top))

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = RESULTS_DIR / f"gate_cv_{ts}.json"
    out.write_text(json.dumps({
        "n_term_records": len(records), "n_sessions": len(set(groups)),
        "artifact_sessions": sorted(artifact),
        "included_artifact_sessions": bool(args.include_artifact_sessions),
        "label_distribution": dict(dist),
        "folds": folds, "seed": args.seed, "tau_reference": args.tau,
        "gate_routing_accuracy_mean": float(np.mean(fold_acc)) if fold_acc else None,
        "gate_routing_accuracy_std": float(np.std(fold_acc)) if fold_acc else None,
        "gate_choice_counts": dict(gate_choice_counts),
        "realized_delta_by_policy": rows,
        "final_model_coefficients": coefs,
        "final_regression_coefficients": reg_coefs,
    }, indent=2, ensure_ascii=False))
    print(f"\nWritten: {out}")

    import pickle
    mp = RESULTS_DIR / "gate_model.pkl"
    with mp.open("wb") as f:
        pickle.dump({"model": final.model, "classes": [c.value for c in final.classes],
                     "feature_names": final.feature_names}, f)
    print(f"Written: {mp}  (all-data fit — for coefficient inspection only)")

    fp = RESULTS_DIR / "gate_folds.pkl"
    with fp.open("wb") as f:
        pickle.dump({"folds": fold_models,
                     "feature_names": list(FEATURE_NAMES),
                     "seed": args.seed}, f)
    print(f"Written: {fp}  ({len(fold_models)} cross-fitted gates — this is what Stage C deploys)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
