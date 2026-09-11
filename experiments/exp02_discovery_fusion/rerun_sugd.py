"""One-off rerun of SUGD discovery only, after fixing the 30s-audio-
truncation bug in `methods/discovery/sugd/sugd.py` (see docs/plan.md /
main_prompt.md "Known unfixed issue" — 84% of the 126 eval-subset
sessions run past 30s, median 136.5s, so the original discovery pass only
ever analyzed a small fraction of most sessions' audio).

Reuses the already-computed, unaffected tfidf/llm_proposal glossaries
(cached under data/glossaries/discovered/{tfidf,llm_proposal}/) instead of
recomputing them, and only re-runs SUGD + fusion (fusion must be redone
since its input ranking changed). Overwrites
data/glossaries/discovered/{sugd,fused}/*.json in place.

Usage
-----
    python experiments/exp02_discovery_fusion/rerun_sugd.py --device cuda:0 --shard 0 --num-shards 2
    python experiments/exp02_discovery_fusion/rerun_sugd.py --device cuda:1 --shard 1 --num-shards 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from methods.discovery.fusion import fuse_candidates  # noqa: E402
from methods.discovery.sugd.sugd import discover as sugd_discover  # noqa: E402

GLOSSARY_ROOT = REPO_ROOT / "data" / "glossaries" / "discovered"


def load_manifest(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    all_pairs = load_manifest(args.manifest)
    if args.limit:
        all_pairs = all_pairs[: args.limit]
    my_pairs = [p for i, p in enumerate(all_pairs) if i % args.num_shards == args.shard]
    print(f"rerun_sugd: shard {args.shard}/{args.num_shards}, {len(my_pairs)}/{len(all_pairs)} pairs, device={args.device}", flush=True)

    t_start = time.time()
    for i, p in enumerate(my_pairs, 1):
        t0 = time.time()
        sid = p["source_text_id"]

        tfidf_cands = [(c["term"], c["score"]) for c in json.loads((GLOSSARY_ROOT / "tfidf" / f"{sid}.json").read_text())["candidates"]]
        llm_terms = json.loads((GLOSSARY_ROOT / "llm_proposal" / f"{sid}.json").read_text())["candidates"]

        sugd_cands = sugd_discover(p["source_media_file"], device=args.device, top_n=20)
        fused = fuse_candidates(sugd_cands, tfidf_cands, llm_terms, top_n=30)

        record = {"source_text_id": sid, "event_id": p["event_id"], "specific_topic": p.get("specific_topic")}

        (GLOSSARY_ROOT / "sugd" / f"{sid}.json").write_text(json.dumps(
            {**record, "candidates": [{"word": c.word, "score": c.score, "entropy": c.entropy, "disagreement": c.disagreement} for c in sugd_cands]},
            ensure_ascii=False, indent=2,
        ))
        (GLOSSARY_ROOT / "fused" / f"{sid}.json").write_text(json.dumps(
            {**record, "candidates": [{"term": t, "score": s} for t, s in fused]},
            ensure_ascii=False, indent=2,
        ))

        elapsed = time.time() - t0
        print(f"[{i}/{len(my_pairs)}] {sid} ({elapsed:.1f}s) sugd={len(sugd_cands)} fused={len(fused)}", flush=True)

    total = time.time() - t_start
    print(f"Shard {args.shard}/{args.num_shards} complete: {len(my_pairs)} pairs in {total:.1f}s ({total / max(len(my_pairs), 1):.1f}s/pair avg)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
