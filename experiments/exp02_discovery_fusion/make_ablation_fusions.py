"""Generate 2-method ablation fusion glossaries, to isolate which of
fusion's two additional input methods (beyond SUGD) is responsible for
fused underperforming SUGD alone (see
results/tables/exp04b_fusion_vs_sugd_under_dynamic_policy.md and
results/tables/exp05_coldstart_analysis.md — both found fusion loses to
SUGD alone, neither isolated why).

Pure CPU, no new discovery inference: reuses the already-computed raw
candidate lists in data/glossaries/discovered/{sugd,tfidf,llm_proposal}/,
recombines them via the same RRF (k=60) rule as the full 3-method fusion,
just with one input method held out at a time.

Writes:
    data/glossaries/discovered/fused_sugd_tfidf/*.json  -- SUGD + TF-IDF only
    data/glossaries/discovered/fused_sugd_llm/*.json    -- SUGD + LLM-proposal only
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from methods.discovery.fusion import reciprocal_rank_fusion  # noqa: E402

GLOSSARY_ROOT = REPO_ROOT / "data/glossaries/discovered"
TOP_N = 30  # matches the full 3-method fused glossary's top_n


def main() -> int:
    pairs = [json.loads(l) for l in (REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl").open()]

    (GLOSSARY_ROOT / "fused_sugd_tfidf").mkdir(parents=True, exist_ok=True)
    (GLOSSARY_ROOT / "fused_sugd_llm").mkdir(parents=True, exist_ok=True)

    for p in pairs:
        sid = p["source_text_id"]
        sugd = json.loads((GLOSSARY_ROOT / "sugd" / f"{sid}.json").read_text())
        tfidf = json.loads((GLOSSARY_ROOT / "tfidf" / f"{sid}.json").read_text())
        llm = json.loads((GLOSSARY_ROOT / "llm_proposal" / f"{sid}.json").read_text())

        sugd_words = [c["word"] for c in sugd["candidates"]]
        tfidf_terms = [c["term"] for c in tfidf["candidates"]]
        llm_terms = list(llm["candidates"])

        record = {"source_text_id": sid, "event_id": p["event_id"], "specific_topic": p.get("specific_topic")}

        fused_sugd_tfidf = reciprocal_rank_fusion({"sugd": sugd_words, "tfidf": tfidf_terms})[:TOP_N]
        (GLOSSARY_ROOT / "fused_sugd_tfidf" / f"{sid}.json").write_text(json.dumps(
            {**record, "candidates": [{"term": t, "score": s} for t, s in fused_sugd_tfidf]},
            ensure_ascii=False, indent=2,
        ))

        fused_sugd_llm = reciprocal_rank_fusion({"sugd": sugd_words, "llm": llm_terms})[:TOP_N]
        (GLOSSARY_ROOT / "fused_sugd_llm" / f"{sid}.json").write_text(json.dumps(
            {**record, "candidates": [{"term": t, "score": s} for t, s in fused_sugd_llm]},
            ensure_ascii=False, indent=2,
        ))

    print(f"Wrote {len(pairs)} sessions x 2 ablation fusions to "
          f"{GLOSSARY_ROOT / 'fused_sugd_tfidf'} and {GLOSSARY_ROOT / 'fused_sugd_llm'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
