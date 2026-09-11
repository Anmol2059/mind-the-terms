"""exp07 -- Retrieval-Augmented Glossary Memory (RAGM). Not one of the 5
planned experiments; added 2026-08-25, directly targeting the one
limitation this thesis has confirmed but not fixed: SUGD's cold-start
problem (exp05 -- a term spoken exactly once has no in-session chance to
be caught, and same-session fusion doesn't rescue it).

Idea, grounded directly in a real, current line of work: training-free
test-time adaptation via retrieval from a growing memory bank, as in
Zancato & Achille's "Train/Test-Time Adaptation with Retrieval" (CVPR
2023) and its ICCV 2025 successor (TT-RAA) for vision-language models --
applied here to glossary discovery instead of classification. EPIC v2.0
sessions cluster into 23 parliamentary events; 19 of those events (122
of 126 sessions) have 2+ sessions on the same debate topic. A term that
is a singleton *within* one session is frequently not a singleton
*across* the event it belongs to.

Method
------
For each session s in event e: build a "memory" glossary by RRF-fusing
every OTHER session's already-computed fused_sugd_llm glossary
(leave-one-out, same technique already used for TF-IDF's background
corpus in Chapter 5), treating each contributing session as one more
"method" in the RRF sum (so a term proposed by more of the event's other
sessions ranks higher in the retrieved memory). Then RRF-fuse this
memory list with the session's own fused_sugd_llm glossary to produce
the final RAGM glossary. Sessions in single-session events (no other
session to retrieve from) fall back to their own fused_sugd_llm glossary
unchanged -- this is the correct behavior, not a bug: there is nothing
to retrieve the first time a topic is ever seen, which is exactly the
cold-start intuition this experiment is testing whether cross-session
memory can otherwise fix.

Pure CPU, no new audio inference -- reuses already-computed
fused_sugd_llm/*.json glossaries (built by exp02's ablation this
session).

Usage
-----
    python experiments/exp07_retrieval_memory/make_ragm_glossaries.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from methods.discovery.fusion import reciprocal_rank_fusion  # noqa: E402

GLOSSARY_ROOT = REPO_ROOT / "data/glossaries/discovered"
SOURCE_COND = "fused_sugd_llm"
OUT_COND = "ragm"
TOP_N = 30


def load_terms(sid: str) -> list[str]:
    path = GLOSSARY_ROOT / SOURCE_COND / f"{sid}.json"
    d = json.loads(path.read_text())
    return [c["term"] for c in d["candidates"]]


def main() -> int:
    pairs = [json.loads(l) for l in (REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl").open()]
    out_dir = GLOSSARY_ROOT / OUT_COND
    out_dir.mkdir(parents=True, exist_ok=True)

    by_event: dict[str, list[dict]] = defaultdict(list)
    for p in pairs:
        by_event[p["event_id"]].append(p)

    n_with_memory = 0
    n_fallback = 0
    for p in pairs:
        sid = p["source_text_id"]
        event = p["event_id"]
        own_terms = load_terms(sid)

        other_sessions = [q for q in by_event[event] if q["source_text_id"] != sid]

        if not other_sessions:
            # No other session in this event -- nothing to retrieve.
            final_terms = own_terms[:TOP_N]
            n_fallback += 1
            memory_size = 0
        else:
            memory_methods = {q["source_text_id"]: load_terms(q["source_text_id"]) for q in other_sessions}
            memory_ranked = reciprocal_rank_fusion(memory_methods)
            memory_terms = [t for t, _ in memory_ranked]
            fused = reciprocal_rank_fusion({"own": own_terms, "memory": memory_terms})
            final_terms = [t for t, _ in fused][:TOP_N]
            n_with_memory += 1
            memory_size = len(memory_terms)

        record = {
            "source_text_id": sid,
            "event_id": event,
            "specific_topic": p.get("specific_topic"),
            "n_other_sessions_in_event": len(other_sessions),
            "memory_pool_size": memory_size,
            "candidates": [{"term": t} for t in final_terms],
        }
        (out_dir / f"{sid}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))

    print(f"Wrote {len(pairs)} RAGM glossaries to {out_dir}")
    print(f"  {n_with_memory} sessions used cross-session memory")
    print(f"  {n_fallback} sessions fell back to own-glossary-only (single-session events)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
