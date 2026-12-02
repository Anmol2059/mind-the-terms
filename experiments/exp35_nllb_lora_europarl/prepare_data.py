"""exp35 step 1 -- in-domain parallel data for a trained MT baseline.

Europarl ES-EN (Helsinki-NLP/europarl, en-es): parliamentary proceedings,
the same register as EPIC. Europarl contains the official record of the
same plenaries EPIC samples, so any pair whose Spanish side shares an
8-gram with a gold EPIC Spanish transcript is dropped before sampling.
Length-filtered (5-80 words, length ratio 0.5-2), deduplicated, then a
fixed random sample is drawn.

Output (gitignored): data/processed/exp35_europarl/{train,val}.jsonl, stats.json
"""

from __future__ import annotations

import json
import os
import random
import re
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE01 = REPO / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
OUT = REPO / "data/processed/exp35_europarl"
N_TRAIN, N_VAL, NGRAM, SEED = 100_000, 1_000, 8, 42


def toks(s: str) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFKC", s.lower()))


def ngrams(t: list[str], n: int) -> set:
    return {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}


def main() -> int:
    os.environ.setdefault("HF_DATASETS_CACHE", str(REPO / "models/hf_cache/datasets"))
    from datasets import load_dataset

    test = set()
    for line in BASE01.open():
        if line.strip():
            test |= ngrams(toks(json.loads(line)["source_normalized"]), NGRAM)
    print(f"EPIC test Spanish {NGRAM}-grams: {len(test)}", flush=True)

    ds = load_dataset("Helsinki-NLP/europarl", "en-es", split="train")
    print(f"Europarl en-es: {len(ds)} pairs", flush=True)

    kept, seen = [], set()
    n_len = n_dup = n_contam = 0
    for i, row in enumerate(ds):
        es, en = row["translation"]["es"].strip(), row["translation"]["en"].strip()
        ne, nn = len(es.split()), len(en.split())
        if not (5 <= ne <= 80 and 5 <= nn <= 80 and 0.5 <= ne / nn <= 2.0):
            n_len += 1
            continue
        if es in seen:
            n_dup += 1
            continue
        seen.add(es)
        if ngrams(toks(es), NGRAM) & test:
            n_contam += 1
            continue
        kept.append({"es": es, "en": en})
        if i % 500_000 == 0:
            print(f"  {i} scanned, {len(kept)} kept, {n_contam} contaminated", flush=True)

    random.Random(SEED).shuffle(kept)
    val, train = kept[:N_VAL], kept[N_VAL:N_VAL + N_TRAIN]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        with (OUT / f"{name}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"europarl_pairs": len(ds), "dropped_length": n_len, "dropped_duplicate": n_dup,
             "dropped_contaminated_8gram": n_contam, "clean_pool": len(kept),
             "train": len(train), "val": len(val), "seed": SEED}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
