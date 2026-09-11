"""exp09 discovery pass: round-trip consistency candidates for all 126
sessions. Not one of the 5 planned experiments -- added 2026-08-27 from
advisor feedback (catches "confidently wrong" errors SUGD structurally
cannot, see methods/discovery/roundtrip/roundtrip.py's docstring).

Reuses exp01 baseline's already-computed `asr_transcript` and
`mt_output` per session (no new forward ASR/MT pass needed) -- only the
reverse (English->Spanish) translation is new compute.

Usage
-----
    python experiments/exp09_roundtrip/discover.py --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from methods.discovery.roundtrip.roundtrip import discover  # noqa: E402

BASELINE_FILE = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
GLOSSARY_DIR = REPO_ROOT / "data/glossaries/discovered/roundtrip"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    GLOSSARY_DIR.mkdir(parents=True, exist_ok=True)
    baseline = [json.loads(l) for l in BASELINE_FILE.open()]
    if args.limit:
        baseline = baseline[: args.limit]

    t0 = time.time()
    for i, b in enumerate(baseline, 1):
        sid = b["source_text_id"]
        out_path = GLOSSARY_DIR / f"{sid}.json"
        if out_path.exists():
            continue
        candidates = discover(b["asr_transcript"], b["mt_output"], device=args.device)
        out_path.write_text(json.dumps({
            "source_text_id": sid,
            "candidates": [{"word": c.word, "score": c.score} for c in candidates],
        }, ensure_ascii=False, indent=2))
        if i % 10 == 0 or i == len(baseline):
            print(f"[{i}/{len(baseline)}] {sid}: {len(candidates)} candidates ({time.time()-t0:.0f}s elapsed)", flush=True)

    print(f"Done. {len(baseline)} sessions, glossaries in {GLOSSARY_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
