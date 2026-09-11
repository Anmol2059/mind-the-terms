"""Deterministic train/eval split for the fine-tuning comparison.

Not one of the thesis's five planned experiments (Ch.7 exp01-05) — this is
an additional comparison point: does LoRA fine-tuning Whisper on real
in-domain audio (the alternative every one of the four external baselines
takes) get further than this thesis's training-free glossary injection,
and at what training cost. Whisper's native input window is a fixed 30
seconds (log-mel spectrogram padded/truncated to that length); training
on longer clips without chunking would silently truncate the audio while
still supervising against the full, longer transcript, a real label
mismatch. Of the 126 ES->EN pairs, exactly 20 have source duration <= 30s,
so those 20 are used as the fine-tuning training set and the remaining
106 as a held-out eval set. This means the fine-tuning comparison is
reported on 106 pairs, not the full 126 used elsewhere in this repo's
results (see docs/plan.md) -- to keep the comparison fair, this thesis's
own baseline and training-free glossary injection numbers are re-derived
on the SAME 106-pair eval split, not compared against their full-126
figures reported elsewhere.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl"
OUT_DIR = REPO_ROOT / "data/eval_subset"

MAX_TRAIN_DURATION_SEC = 30


def main() -> None:
    pairs = [json.loads(l) for l in MANIFEST.open()]
    train = [p for p in pairs if (p["source_duration_sec"] or 9999) <= MAX_TRAIN_DURATION_SEC]
    eval_ = [p for p in pairs if (p["source_duration_sec"] or 9999) > MAX_TRAIN_DURATION_SEC]

    train_path = OUT_DIR / "finetune_train_split.jsonl"
    eval_path = OUT_DIR / "finetune_eval_split.jsonl"
    with train_path.open("w") as f:
        for p in train:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with eval_path.open("w") as f:
        for p in eval_:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    total_train_sec = sum(p["source_duration_sec"] for p in train)
    print(f"train: {len(train)} pairs, {total_train_sec}s ({total_train_sec/60:.1f} min) -> {train_path}")
    print(f"eval:  {len(eval_)} pairs -> {eval_path}")


if __name__ == "__main__":
    main()
