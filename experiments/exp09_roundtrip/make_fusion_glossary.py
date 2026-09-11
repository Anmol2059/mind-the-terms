"""exp09 fusion step: RRF-fuse SUGD + LLM-proposal + round-trip candidates
into one glossary, in TF-IDF's former slot (TF-IDF was diagnosed this
session as the specific cause of fusion's underperformance -- see
results/tables/exp02b_fusion_ablation.md -- and replaced with round-trip
consistency, a signal that targets a real, different failure mode
SUGD+LLM alone cannot: confidently-wrong transcriptions, not just
uncertain ones).

Pure CPU, no new inference: reuses already-computed candidate lists in
data/glossaries/discovered/{sugd,llm_proposal,roundtrip}/, RRF-fused
(k=60, same rule as every other fusion in this thesis).

Writes: data/glossaries/discovered/fused_sugd_llm_roundtrip/*.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from methods.discovery.fusion import reciprocal_rank_fusion  # noqa: E402

GLOSSARY_ROOT = REPO_ROOT / "data/glossaries/discovered"
TOP_N = 30
OUT_DIR = GLOSSARY_ROOT / "fused_sugd_llm_roundtrip"


def main() -> int:
    pairs = [json.loads(l) for l in (REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl").open()]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    n_missing_roundtrip = 0
    for p in pairs:
        sid = p["source_text_id"]
        sugd = json.loads((GLOSSARY_ROOT / "sugd" / f"{sid}.json").read_text())
        llm = json.loads((GLOSSARY_ROOT / "llm_proposal" / f"{sid}.json").read_text())
        roundtrip_path = GLOSSARY_ROOT / "roundtrip" / f"{sid}.json"
        if not roundtrip_path.exists():
            n_missing_roundtrip += 1
            roundtrip_words: list[str] = []
        else:
            roundtrip = json.loads(roundtrip_path.read_text())
            roundtrip_words = [c["word"] for c in roundtrip["candidates"]]

        sugd_words = [c["word"] for c in sugd["candidates"]]
        llm_terms = list(llm["candidates"])

        fused = reciprocal_rank_fusion({"sugd": sugd_words, "llm": llm_terms, "roundtrip": roundtrip_words})[:TOP_N]

        record = {"source_text_id": sid, "event_id": p["event_id"], "specific_topic": p.get("specific_topic")}
        (OUT_DIR / f"{sid}.json").write_text(json.dumps(
            {**record, "candidates": [{"term": t, "score": s} for t, s in fused]},
            ensure_ascii=False, indent=2,
        ))

    if n_missing_roundtrip:
        print(f"WARNING: {n_missing_roundtrip} sessions had no roundtrip glossary, treated as empty for those.")
    print(f"Wrote {len(pairs)} fused_sugd_llm_roundtrip glossaries to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
