"""exp17: does glossary injection help MORE on a genuinely weaker ASR model?

Direct test of the hypothesis exp12/exp15/exp16 all point at: injection
only has room to help where baseline errors are common. Whisper large-v3
is strong enough that baseline is already 92-99% correct on this thesis's
discovered terms. This repeats exp12's exact methodology (baseline vs.
prompt-only, scored against EPIC's gold Spanish transcript, grounded/
ungrounded split, paired bootstrap significance) on `openai/whisper-small`
(244M params vs. large-v3's 1.55B) -- a model weak enough to plausibly
have real headroom, and representative of what many real-world/low-
resource interpreting deployments can actually afford to run.

Logit-biasing is deliberately NOT tested here -- exp12 found it never
once showed a positive effect across 9 glossaries on large-v3, and often
hurt. Testing only prompt-only against baseline keeps this experiment
focused on the one open question that matters.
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

from methods.graph.term_graph import _tokens  # noqa: E402
from methods.injection.small_model_apply import transcribe_with_plan  # noqa: E402
from scripts.common.metrics import term_acc  # noqa: E402

MODEL_NAME = "openai/whisper-small"
GLOSSARY_DIR = REPO_ROOT / "data/glossaries/discovered/fused_sugd_gemini"  # tonight's new best-TermAcc glossary
BASELINE_FILE = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
RESULTS_DIR = REPO_ROOT / "experiments/exp17_small_asr/results"
TOP_N = 6

_MANIFEST: dict[str, str] | None = None


def audio_path(sid: str) -> str:
    global _MANIFEST
    if _MANIFEST is None:
        pairs = [json.loads(l) for l in (REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl").open()]
        _MANIFEST = {p["source_text_id"]: p["source_media_file"] for p in pairs}
    return _MANIFEST[sid]


def glossary_terms(sid: str) -> list[str]:
    d = json.loads((GLOSSARY_DIR / f"{sid}.json").read_text())
    return [c["term"] for c in d["candidates"]][:TOP_N]


def split_grounded(terms: list[str], source_text: str) -> tuple[list[str], list[str]]:
    src_toks = set(_tokens(source_text))
    grounded, ungrounded = [], []
    for t in terms:
        tt = _tokens(t)
        (grounded if tt and any(x in src_toks for x in tt) else ungrounded).append(t)
    return grounded, ungrounded


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.checkpoint is None:
        suffix = f"_shard{args.shard}of{args.num_shards}" if args.num_shards > 1 else ""
        args.checkpoint = RESULTS_DIR / f".checkpoint_small_asr{suffix}.json"

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    base_all = [json.loads(l) for l in BASELINE_FILE.open()]
    if args.limit:
        base_all = base_all[: args.limit]
    baseline = [b for i, b in enumerate(base_all) if i % args.num_shards == args.shard]
    log(f"exp17 small-ASR push check ({MODEL_NAME}): shard {args.shard}/{args.num_shards}, {len(baseline)} sessions")

    records: list[dict] = []
    done: set[str] = set()
    if args.checkpoint.exists():
        records = json.loads(args.checkpoint.read_text())
        done = {r["source_text_id"] for r in records}
        log(f"Resuming: {len(done)} already done")

    t0 = time.time()
    n = 0
    for i, base in enumerate(baseline, 1):
        sid = base["source_text_id"]
        if sid in done:
            continue
        gold = base["source_normalized"]
        terms = glossary_terms(sid)
        grounded, ungrounded = split_grounded(terms, gold)

        asr_baseline = transcribe_with_plan(audio_path(sid), MODEL_NAME, [], [], [], device=args.device)
        asr_prompt = transcribe_with_plan(audio_path(sid), MODEL_NAME, terms, [], [], device=args.device) if terms else asr_baseline

        def score(hyp: str, term_list: list[str]) -> dict:
            if not term_list:
                return {"hits": 0, "total": 0, "score": None}
            r = term_acc([gold], [hyp], glossary=term_list)
            return {"hits": r.hits, "total": r.total, "score": r.score}

        records.append({
            "source_text_id": sid, "terms_grounded": grounded, "terms_ungrounded": ungrounded,
            "baseline": {"grounded": score(asr_baseline, grounded), "ungrounded": score(asr_baseline, ungrounded)},
            "prompt_only": {"grounded": score(asr_prompt, grounded), "ungrounded": score(asr_prompt, ungrounded)},
        })
        args.checkpoint.write_text(json.dumps(records, ensure_ascii=False))
        n += 1
        if i % 10 == 0 or i == len(baseline):
            log(f"  [{i}/{len(baseline)}] {sid} ({(time.time()-t0)/max(n,1):.1f}s/session)")

    if args.num_shards > 1:
        log(f"Shard {args.shard}/{args.num_shards} complete: {len(records)} sessions -> {args.checkpoint}")
        return 0

    out = RESULTS_DIR / f"small_asr_push_check_{timestamp}.json"
    out.write_text(json.dumps({"model": MODEL_NAME, "n_sessions": len(records), "records": records}, indent=2, ensure_ascii=False))
    log(f"Written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
