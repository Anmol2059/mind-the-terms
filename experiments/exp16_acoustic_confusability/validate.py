"""exp16: does acoustic-confusability (cross-attention entropy,
methods/discovery/acoustic/acoustic_confusability.py) actually correlate
with real transcription errors?

Same validation discipline as exp12 applied to every other discovery
signal in this thesis: a plausible-sounding mechanism is not evidence
until checked against the gold transcript directly. Decode each session
once with acoustic-confusability scoring, align the decoded words against
EPIC's gold Spanish transcript (difflib, same convention SUGD's own
disagreement scoring already uses), and test whether words that do NOT
match the gold transcript (real transcription errors) have higher
acoustic-confusability scores than words that do match (correct output).

If they do -- with a real, tested effect size, not just eyeballing -- this
is a validated, genuinely novel-to-this-thesis discovery signal (reads
audio-to-text attention directly, no sampling, no text-level reasoning).
If they don't, that's the honest result, reported the same way as every
negative finding this session.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import unicodedata
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from methods.discovery.acoustic.acoustic_confusability import decode_with_acoustic_confusability  # noqa: E402

BASELINE_FILE = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
RESULTS_DIR = REPO_ROOT / "experiments/exp16_acoustic_confusability/results"

_MANIFEST: dict[str, str] | None = None


def audio_path(sid: str) -> str:
    global _MANIFEST
    if _MANIFEST is None:
        pairs = [json.loads(l) for l in (REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl").open()]
        _MANIFEST = {p["source_text_id"]: p["source_media_file"] for p in pairs}
    return _MANIFEST[sid]


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.casefold())
    return "".join(c for c in s if unicodedata.category(c) != "Mn").strip(".,;:!?¿¡\"'")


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
        args.checkpoint = RESULTS_DIR / f".checkpoint_acoustic{suffix}.json"

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    baseline = [json.loads(l) for l in BASELINE_FILE.open()]
    if args.limit:
        baseline = baseline[: args.limit]
    baseline = [b for i, b in enumerate(baseline) if i % args.num_shards == args.shard]
    log(f"exp16 acoustic confusability validation: shard {args.shard}/{args.num_shards}, {len(baseline)} sessions")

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
        gold_words = [_norm(w) for w in base["source_normalized"].split()]
        decoded = decode_with_acoustic_confusability(audio_path(sid), device=args.device)
        decoded_words_norm = [_norm(w) for w, _ in decoded]

        matcher = SequenceMatcher(a=gold_words, b=decoded_words_norm, autojunk=False)
        correct = [False] * len(decoded)
        for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for j in range(j1, j2):
                    correct[j] = True

        records.append({
            "source_text_id": sid,
            "words": [{"word": w, "acoustic_confusability": s, "correct": c}
                      for (w, s), c in zip(decoded, correct)],
        })
        args.checkpoint.write_text(json.dumps(records, ensure_ascii=False))
        n += 1
        if i % 10 == 0 or i == len(baseline):
            log(f"  [{i}/{len(baseline)}] {sid} n_words={len(decoded)} ({(time.time()-t0)/max(n,1):.1f}s/session)")

    if args.num_shards > 1:
        log(f"Shard {args.shard}/{args.num_shards} complete: {len(records)} sessions -> {args.checkpoint}")
        return 0

    out = RESULTS_DIR / f"acoustic_validation_{timestamp}.json"
    out.write_text(json.dumps({"n_sessions": len(records), "records": records}, indent=2, ensure_ascii=False))
    log(f"Written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
