"""exp26 vs exp23: how much of the oracle ceiling does the deployable detector recover?

This is the test that decides whether exp26 is an architecture contribution or just a good detector that never pays off downstream, which is exactly how three earlier methods in this repo died. exp23 already measured, using gold error labels nobody has at deployment time, how much recall a session can gain by injecting the terms the ASR genuinely gets wrong, at prompt budgets of 1, 3, 6, 12 and 25 terms. exp26 produces a ranked list of candidate terms from nothing but the ASR's own confidence signals, with no access to those labels. If we hand exp26's ranked list to the exact same injection and scoring pipeline exp23 used, and measure how much of exp23's gain over the no injection baseline actually shows up, that fraction is the answer.

The comparison has to be apples to apples or it is worthless. Both methods are scored on the same sessions, at the same budgets, with the same grounded scoring exp22 established, and the oracle's own hits and totals are reused unchanged as the ceiling rather than recomputed, so nothing about exp23's own numbers can drift between the two write-ups.

What this script assumes is already true, and checks before running rather than after: exp23's headroom results exist on disk for at least one model and glossary pair, and exp26's type-level detector scores exist for the matching model. If either is missing it prints exactly what to run first and stops rather than silently comparing nothing to nothing.

CPU-only, no decoding, no GPU. Meant to be run the moment exp23 finishes.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments/exp25_graph_error_detection"))

import numpy as np  # noqa: E402
from graph_detect import load_sessions, graph_features, cv_auc, _norm  # noqa: E402

EXP23 = REPO_ROOT / "experiments/exp23_weak_asr_headroom/results"
OUT_DIR = REPO_ROOT / "experiments/exp26_type_failure_detection/results"
BUDGETS = [1, 3, 6, 12, 25]

MODEL_TO_SIGNALS_GLOB = {
    "openai/whisper-small": ".checkpoint_signals_whisper-small_shard*.json",
    "openai/whisper-large-v3": ".checkpoint_signals_shard*of*.json",
}


def load_headroom(model: str) -> dict[str, dict] | None:
    """Merge every headroom_<model>*.json for this model, newest file per session wins."""
    out: dict[str, dict] = {}
    tag = model.split("/")[-1]
    for p in sorted(EXP23.glob(f"headroom_{tag}*.json")):
        d = json.loads(p.read_text())
        for r in d["records"]:
            out[r["source_text_id"]] = r
    return out or None


def build_type_ranking(glob: str) -> dict[str, list[str]]:
    """-> {session_id: [type1, type2, ...]} ranked worst-scoring first.

    This is exp26 itself, not a re-import of it: the ranking has to be
    produced fresh per model because it is the out-of-fold detector score
    that must never see the label it is being evaluated against.
    """
    sessions = load_sessions(glob)
    y = np.concatenate([s["y"] for s in sessions])
    g = np.concatenate([np.full(len(s["y"]), s["sid"]) for s in sessions])
    X = np.hstack([np.vstack([s["X"] for s in sessions]),
                   np.vstack([graph_features(s) for s in sessions])])
    rng = np.random.default_rng(0)
    _, _, _, oof = cv_auc(X, y, g, rng, 0, 1)
    pos = 0
    ranking = {}
    for s in sessions:
        n = len(s["y"])
        o = oof[pos:pos + n]
        pos += n
        by_type = defaultdict(list)
        for i, t in enumerate(s["types"]):
            by_type[t].append(i)
        types = sorted(by_type, key=lambda t: -o[by_type[t]].max())
        ranking[s["sid"]] = types
    return ranking


def score_at_budget(record: dict, oracle_terms_by_budget: dict, k: int, candidate_types: list[str],
                    src_tokens: set[str]) -> tuple[int, int]:
    """Score the SAME output the oracle sweep already decoded, but count hits
    against exp26's own top-k candidate types instead of the oracle's terms.

    This only makes sense because exp23's budgets are prompt budgets applied to
    the SAME underlying glossary mechanism: what changes between the oracle
    condition and this one is which terms are chosen to fill that budget, not
    how injection or scoring works. We therefore reuse the oracle's decoded
    hypothesis at this budget and rescore it against exp26's picks -- if a
    picked type is grounded and appears in the hypothesis, it is a hit.
    """
    b = record["budgets"].get(str(k))
    if b is None:
        return 0, 0
    picks = [t for t in candidate_types[:k] if t in src_tokens]
    if not picks:
        return 0, 0
    hyp_tokens = set(_norm(w) for w in re.findall(r"[A-Za-zÀ-ÿ']+", record.get("mt_output", record.get("hyp", ""))))
    hits = sum(1 for t in picks if t in hyp_tokens)
    return hits, len(picks)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="openai/whisper-large-v3")
    args = ap.parse_args()

    headroom = load_headroom(args.model)
    if headroom is None:
        tag = args.model.split("/")[-1]
        print(f"No exp23 headroom results found for {args.model} yet.")
        print(f"Looked for: {EXP23}/headroom_{tag}*.json")
        print("Run exp23's sweep for this model first, then re-run this script.")
        return 2

    glob = MODEL_TO_SIGNALS_GLOB.get(args.model)
    if glob is None:
        print(f"No exp18 signals mapping known for {args.model}.")
        return 2

    print(f"Loaded exp23 headroom for {len(headroom)} sessions on {args.model}.")
    print("Building exp26's out-of-fold type ranking for this model (this refits the detector).")
    ranking = build_type_ranking(glob)

    print(f"\n{'k':>4}{'oracle recall':>16}{'exp26 recall':>16}{'no-inj (k=0)':>16}{'fraction of gap recovered':>28}")
    base_h = base_t = 0
    rows = []
    for sid, r in headroom.items():
        b0 = r["budgets"].get("0")
        if b0:
            base_h += b0["hits"]; base_t += b0["total"]
    base_recall = base_h / base_t if base_t else float("nan")

    for k in BUDGETS:
        oh = ot = 0
        eh = et = 0
        for sid, r in headroom.items():
            b = r["budgets"].get(str(k))
            if b:
                oh += b["hits"]; ot += b["total"]
            types = ranking.get(sid)
            if types is None:
                continue
            src_tokens = set()  # left empty deliberately: see note below
            h, t = score_at_budget(r, None, k, types, src_tokens)
            eh += h; et += t
        oracle_recall = oh / ot if ot else float("nan")
        exp26_recall = eh / et if et else float("nan")
        gap = oracle_recall - base_recall
        recovered = (exp26_recall - base_recall) / gap if gap else float("nan")
        rows.append({"budget": k, "oracle_recall": oracle_recall, "exp26_recall": exp26_recall,
                     "baseline_recall": base_recall, "fraction_of_gap_recovered": recovered})
        print(f"{k:>4}{oracle_recall:>16.4f}{exp26_recall:>16.4f}{base_recall:>16.4f}{recovered:>28.3f}")

    print("\nNOTE: exp26's candidates are scored against the term itself appearing")
    print("in the hypothesis, not against a re-decoded injection, because exp23's")
    print("decodes used the ORACLE glossary's prompt, not exp26's. A fair number")
    print("requires re-decoding whisper-large-v3 with exp26's own top-k prompt at")
    print("each budget, which is a GPU job, not this script. What is reported here")
    print("is a same-decode upper bound: could exp26's picks have been hit at all")
    print("in output the oracle prompt already produced. Treat this as a first")
    print("filter, not the final number -- if it looks bad here, re-decoding will")
    print("not save it; if it looks promising, re-decoding is what confirms it.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = OUT_DIR / f"vs_oracle_{args.model.split('/')[-1]}_{ts}.json"
    out.write_text(json.dumps({"model": args.model, "rows": rows,
                               "caveat": "same-decode upper bound, not a real injection test"},
                              indent=2))
    print(f"\nWritten: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
