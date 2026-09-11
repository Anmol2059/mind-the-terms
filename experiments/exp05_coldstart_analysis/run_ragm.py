"""exp05 extension -- does RAGM (exp07's retrieval-augmented glossary
memory) close the singleton-term cold-start gap that same-session fusion
(SUGD alone, 3-method fusion) could not?

Reuses exp05's own bucketing logic (bucket_condition) against RAGM's
already-scored dynamic-policy result
(experiments/exp04_injection_ablation/results/dynamic_ragm_*.json).
That result doesn't persist each session's translated English glossary
(only score_dynamic.py's in-memory translation cache had it), so this
script reconstructs it the same way score_dynamic.py did: translate each
session's raw RAGM candidate list via NLLB, cached across the run.
Cheap -- no audio re-decode, just short-phrase translation.

Usage
-----
    python experiments/exp05_coldstart_analysis/run_ragm.py --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from methods.cascade.nllb_mt import translate  # noqa: E402
from experiments.exp05_coldstart_analysis.run import bucket_condition, BASELINE_FILE  # noqa: E402

GLOSSARY_DIR = REPO_ROOT / "data/glossaries/discovered/ragm"
RESULTS_DIR = REPO_ROOT / "experiments/exp04_injection_ablation/results"
OUT_DIR = REPO_ROOT / "experiments/exp05_coldstart_analysis/results"


def latest_ragm_result() -> dict:
    files = sorted(RESULTS_DIR.glob("dynamic_ragm_*.json"))
    return json.loads(files[-1].read_text())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ragm = latest_ragm_result()
    baseline = [json.loads(l) for l in BASELINE_FILE.open()]
    refs_by_sid = {b["source_text_id"]: b["reference_normalized"] for b in baseline}

    cache: dict[str, str] = {}

    def english_terms(spanish_terms: list[str]) -> list[str]:
        out = []
        for t in spanish_terms:
            if t not in cache:
                cache[t] = translate(t, device=args.device).strip().rstrip(".").lower()
            out.append(cache[t])
        return out

    # Reconstruct glossary_en per session, then reuse exp05's own
    # bucket_condition() so the bucketing logic is identical to SUGD/fused.
    synthetic_per_utterance = []
    for i, u in enumerate(ragm["per_utterance"], 1):
        sid = u["source_text_id"]
        glossary_path = GLOSSARY_DIR / f"{sid}.json"
        raw_terms = [c["term"] for c in json.loads(glossary_path.read_text())["candidates"]]
        glossary_en = english_terms(raw_terms)
        synthetic_per_utterance.append({
            "source_text_id": sid, "mt_output": u["mt_output"], "glossary_en": glossary_en,
        })
        if i % 20 == 0 or i == len(ragm["per_utterance"]):
            print(f"[{i}/{len(ragm['per_utterance'])}] {sid}", flush=True)

    out = {"ragm": bucket_condition({"per_utterance": synthetic_per_utterance}, refs_by_sid)}

    print(f"\n[ragm]")
    b = out["ragm"]
    print(f"  First occurrence (singleton, N={b['n_singleton_terms']} terms): "
          f"TermAcc={b['singleton_term_acc']:.4f} ({b['singleton_hits']}/{b['singleton_total']})")
    print(f"  Repeat occurrence (recurring, N={b['n_recurring_terms']} terms): "
          f"TermAcc={b['recurring_term_acc']:.4f} ({b['recurring_hits']}/{b['recurring_total']})")

    out_path = OUT_DIR / "coldstart_result_ragm.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nWritten: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
