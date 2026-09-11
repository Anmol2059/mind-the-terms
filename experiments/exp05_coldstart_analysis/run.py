"""exp05_coldstart_analysis: first-occurrence vs. repeat-occurrence TermAcc,
SUGD alone vs. fused discovery (thesis Ch.7 S7.5, Ch.5 S5.2.3).

Directly tests SUGD's documented cold-start limitation: "SUGD... does not
solve the problem of a term that is spoken exactly once and never again"
(Ch.5 S5.2.3). Since SUGD in this thesis scores each session as a single
non-causal pass (Ch.5's own clarification: "within-session history is
available in full by construction... no separate memory mechanism is
needed for the offline evaluation of Chapter 7"), the cold-start signal
does not manifest as "missed the first instance of a term that recurs" --
it manifests as: a term occurring exactly once in a session gives SUGD
exactly one chance for elevated decoder uncertainty to flag it, while a
term occurring 2+ times gives it multiple independent chances (any one
of which triggers inclusion in the candidate list, since matching is by
term type, not occurrence instance).

Operational definitions used here (stated explicitly since the thesis
text does not fix the exact bucketing procedure):
  - "First occurrence" (singleton): a domain term occurring exactly once
    in a session's reference transcript -- the worst case for SUGD's
    cold-start limitation, no repeat chance available.
  - "Repeat occurrence" (recurring): a domain term occurring 2+ times --
    at least one occurrence beyond the first.
TermAcc is occurrence-counted per Ch.3 S3.3.3 (a term occurring N times
contributes N to the denominator), so a recurring term's bucket includes
credit for every occurrence, not just occurrences after the first --
this is a corpus-level bucketing by term-occurrence-count, not a
per-instance first/second/third labeling (the underlying occurrence-
counted TermAcc metric does not track which specific occurrence was
rendered correctly, only how many of N were).

Needs zero new inference: exp02's already-scored sugd/fused results
(post-SUGD-truncation-fix rescore) already saved each session's
mt_output and English glossary; this script only recomputes the
per-term (got, need) breakdown TermAcc's own implementation already
computes internally but does not persist to the saved JSON.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from methods.eval.term_acc import term_acc  # noqa: E402

BASELINE_FILE = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
EXP02_RESULTS = REPO_ROOT / "experiments/exp02_discovery_fusion/results"
RESULTS_DIR = REPO_ROOT / "experiments/exp05_coldstart_analysis/results"


def latest(condition: str) -> dict:
    files = sorted(EXP02_RESULTS.glob(f"{condition}_*.json"))
    return json.loads(files[-1].read_text())


def bucket_condition(condition_data: dict, refs_by_sid: dict[str, str]) -> dict:
    singleton_hits = singleton_total = 0
    recurring_hits = recurring_total = 0
    n_singleton_terms = n_recurring_terms = 0

    for u in condition_data["per_utterance"]:
        sid = u["source_text_id"]
        ref = refs_by_sid[sid]
        result = term_acc([ref], [u["mt_output"]], glossary=u["glossary_en"])
        for term, (got, need) in result.per_term.items():
            if need == 1:
                singleton_hits += got
                singleton_total += need
                n_singleton_terms += 1
            else:
                recurring_hits += got
                recurring_total += need
                n_recurring_terms += 1

    return {
        "singleton_hits": singleton_hits, "singleton_total": singleton_total,
        "singleton_term_acc": singleton_hits / singleton_total if singleton_total else 0.0,
        "n_singleton_terms": n_singleton_terms,
        "recurring_hits": recurring_hits, "recurring_total": recurring_total,
        "recurring_term_acc": recurring_hits / recurring_total if recurring_total else 0.0,
        "n_recurring_terms": n_recurring_terms,
    }


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    baseline = [json.loads(l) for l in BASELINE_FILE.open()]
    refs_by_sid = {b["source_text_id"]: b["reference_normalized"] for b in baseline}

    sugd = latest("sugd")
    fused = latest("fused")
    print(f"sugd result: {EXP02_RESULTS}, n_sessions={sugd['n_sessions']}")
    print(f"fused result: n_sessions={fused['n_sessions']}")

    out = {
        "sugd": bucket_condition(sugd, refs_by_sid),
        "fused": bucket_condition(fused, refs_by_sid),
    }

    for cond, b in out.items():
        print(f"\n[{cond}]")
        print(f"  First occurrence (singleton, N={b['n_singleton_terms']} terms): "
              f"TermAcc={b['singleton_term_acc']:.4f} ({b['singleton_hits']}/{b['singleton_total']})")
        print(f"  Repeat occurrence (recurring, N={b['n_recurring_terms']} terms): "
              f"TermAcc={b['recurring_term_acc']:.4f} ({b['recurring_hits']}/{b['recurring_total']})")

    out_path = RESULTS_DIR / "coldstart_result.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nWritten: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
