"""exp41 -- LaBSE cross-lingual/semantic similarity as a training-free
complement to COMET-Kiwi/COMET-DA, per Luis's suggestion that the paper
should not lean on TermAcc alone since interpretation is paraphrase, not
exact wording.

Scored two ways, both segment-level, on the w=2 headline condition
(exp37's saved unbiased/biased translations):
  (a) reference vs. hypothesis (English vs. English) -- same comparison
      COMET-DA makes, but with a generic, non-MT-specific embedding model
      instead of a metric trained on human MT-quality judgments.
  (b) source vs. hypothesis (Spanish vs. English) -- same comparison
      COMET-Kiwi makes, cross-lingually, again with a generic embedding
      model instead of a trained QE model.

Purpose: check whether the bias's terminology gain comes with any
semantic-fidelity cost that COMET might be missing, using a metric with a
completely different training objective (LaBSE is trained for cross-
lingual sentence retrieval, not for correlating with human MT-quality
judgments the way COMET is).

CPU only (no GPU needed), one persistent process so the model loads once.

    python experiments/exp41_labse_semantic/run.py --model whisper-large-v3
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from methods.eval.labse_sim import cosine_similarity  # noqa: E402
from methods.eval.significance import paired_bootstrap_mean  # noqa: E402
from methods.eval.normalization import normalize_epic_transcript  # noqa: E402

RESULTS = REPO / "experiments/exp41_labse_semantic/results"
R37 = REPO / "experiments/exp37_asr_grounded_w2/results"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E34 = _load("exp34_run", REPO / "experiments/exp34_headline_quality_oracle/run.py")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="whisper-large-v3")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    sessions = E34.E28.load_baseline()
    base = {r["source_text_id"]: r["asr0_mt0"]["mt"] for r in json.loads(E34.CKPTS[args.model].read_text())}
    biased = json.loads((R37 / f".checkpoint_{args.model}_w2.json").read_text())

    sids = sorted(set(sessions) & set(base) & set(biased))
    src = [sessions[s]["source"] for s in sids]
    ref = [normalize_epic_transcript(sessions[s]["reference"]) for s in sids]
    hyp_before = [normalize_epic_transcript(base[s]) for s in sids]
    hyp_after = [normalize_epic_transcript(biased[s]) for s in sids]

    print(f"{len(sids)} sessions, computing LaBSE similarity (this loads the model once)...", flush=True)
    ref_vs_before = cosine_similarity(ref, hyp_before)
    ref_vs_after = cosine_similarity(ref, hyp_after)
    src_vs_before = cosine_similarity(src, hyp_before)
    src_vs_after = cosine_similarity(src, hyp_after)

    ref_stats = paired_bootstrap_mean(ref_vs_after, ref_vs_before)
    src_stats = paired_bootstrap_mean(src_vs_after, src_vs_before)

    report = {
        "generated": datetime.now().isoformat(timespec="seconds"), "model": args.model, "n": len(sids),
        "ref_vs_hyp": {
            "before_mean": sum(ref_vs_before) / len(sids), "after_mean": sum(ref_vs_after) / len(sids),
            "delta": ref_stats["delta"], "p": ref_stats["p_value"],
        },
        "src_vs_hyp": {
            "before_mean": sum(src_vs_before) / len(sids), "after_mean": sum(src_vs_after) / len(sids),
            "delta": src_stats["delta"], "p": src_stats["p_value"],
        },
    }
    print(json.dumps(report, indent=1))
    f = RESULTS / f"labse_{args.model}_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {f.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
