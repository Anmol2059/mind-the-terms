"""exp02_discovery_fusion: run all three discovery methods (SUGD, TF-IDF,
LLM-based proposal) plus rank fusion over the eval subset, and write the
resulting glossaries.

This does not yet score TermAcc/Composite with these glossaries fed into
the cascade (that's the actual exp02 experiment per thesis Ch.7 S7.2, and
still needs the ranking/injection stages from Ch.6 wired in first) — this
script's job is to produce the discovered glossaries themselves, which is
the precondition for everything downstream (exp02's own scoring, exp03's
ranking comparison, exp05's cold-start analysis, and TermAcc finally
becoming computable for exp01's still-TBD cells).

Supports sharding across multiple GPUs: `--device cuda:0 --shard 0
--num-shards 2` processes roughly the first half of pairs, `--device
cuda:1 --shard 1 --num-shards 2` the second half, so two instances of
this script can run in parallel on a 2-GPU machine.

Usage
-----
    python experiments/exp02_discovery_fusion/run.py --device cuda:0 --shard 0 --num-shards 2
    python experiments/exp02_discovery_fusion/run.py --device cuda:1 --shard 1 --num-shards 2
    python experiments/exp02_discovery_fusion/run.py --limit 5   # quick check, single process
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from methods.discovery.fusion import fuse_candidates  # noqa: E402
from methods.discovery.llm_proposal.llm_proposal import propose_terms  # noqa: E402
from methods.discovery.sugd.sugd import discover as sugd_discover  # noqa: E402
from methods.discovery.tfidf.tfidf_extraction import extract_candidates  # noqa: E402
from methods.eval.normalization import normalize_epic_transcript  # noqa: E402

GLOSSARY_ROOT = REPO_ROOT / "data" / "glossaries" / "discovered"
LOGS_ROOT = REPO_ROOT / "results" / "logs" / "exp02_discovery_fusion"


def load_manifest(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard", type=int, default=0, help="This process's shard index (0-based).")
    ap.add_argument("--num-shards", type=int, default=1, help="Total number of parallel shards.")
    ap.add_argument("--limit", type=int, default=None, help="Cap total pairs processed (before sharding), for a quick check.")
    args = ap.parse_args()

    for sub in ("sugd", "tfidf", "llm_proposal", "fused"):
        (GLOSSARY_ROOT / sub).mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_log_dir = LOGS_ROOT / f"shard{args.shard}of{args.num_shards}_{timestamp}"
    run_log_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    all_pairs = load_manifest(args.manifest)
    if args.limit:
        all_pairs = all_pairs[: args.limit]
    my_pairs = [p for i, p in enumerate(all_pairs) if i % args.num_shards == args.shard]
    log(f"exp02_discovery_fusion: shard {args.shard}/{args.num_shards}, "
        f"{len(my_pairs)}/{len(all_pairs)} pairs, device={args.device}")

    # Background corpus for TF-IDF: every OTHER pair's normalized source
    # transcript (leave-one-out per target pair, computed lazily below).
    all_source_texts = {
        p["source_text_id"]: normalize_epic_transcript(open(p["source_transcript_file"], encoding="utf-8").read())
        for p in all_pairs
    }

    t_start = time.time()
    for i, p in enumerate(my_pairs, 1):
        t0 = time.time()
        sid = p["source_text_id"]
        target_text = all_source_texts[sid]
        background_texts = [t for k, t in all_source_texts.items() if k != sid]

        sugd_cands = sugd_discover(p["source_media_file"], device=args.device, top_n=20)
        tfidf_cands = extract_candidates(target_text, background_texts, top_n=20)
        llm_terms = propose_terms(target_text, topic=p.get("specific_topic", ""), device=args.device)
        fused = fuse_candidates(sugd_cands, tfidf_cands, llm_terms, top_n=30)

        record = {"source_text_id": sid, "event_id": p["event_id"], "specific_topic": p.get("specific_topic")}

        (GLOSSARY_ROOT / "sugd" / f"{sid}.json").write_text(json.dumps(
            {**record, "candidates": [{"word": c.word, "score": c.score, "entropy": c.entropy, "disagreement": c.disagreement} for c in sugd_cands]},
            ensure_ascii=False, indent=2,
        ))
        (GLOSSARY_ROOT / "tfidf" / f"{sid}.json").write_text(json.dumps(
            {**record, "candidates": [{"term": t, "score": s} for t, s in tfidf_cands]},
            ensure_ascii=False, indent=2,
        ))
        (GLOSSARY_ROOT / "llm_proposal" / f"{sid}.json").write_text(json.dumps(
            {**record, "candidates": llm_terms}, ensure_ascii=False, indent=2,
        ))
        (GLOSSARY_ROOT / "fused" / f"{sid}.json").write_text(json.dumps(
            {**record, "candidates": [{"term": t, "score": s} for t, s in fused]},
            ensure_ascii=False, indent=2,
        ))

        elapsed = time.time() - t0
        log(f"[{i}/{len(my_pairs)}] {sid} ({elapsed:.1f}s) "
            f"sugd={len(sugd_cands)} tfidf={len(tfidf_cands)} llm={len(llm_terms)} fused={len(fused)} "
            f"top_fused={[t for t, _ in fused[:5]]}")

    total = time.time() - t_start
    log(f"Shard {args.shard}/{args.num_shards} complete: {len(my_pairs)} pairs in {total:.1f}s "
        f"({total / max(len(my_pairs), 1):.1f}s/pair avg)")

    (run_log_dir / "run.log").write_text("\n".join(log_lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
