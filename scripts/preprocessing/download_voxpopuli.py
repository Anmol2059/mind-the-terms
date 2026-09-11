"""Fetch only the VoxPopuli splits this thesis needs.

Why this exists instead of a one-line `load_dataset` call
--------------------------------------------------------
`load_dataset("facebook/voxpopuli", "en", split="validation")` looks like it
downloads one split. It does not: in `datasets` 5.x the config's data files are
all resolved and fetched before the split selection is applied, so asking for
the 1753-utterance dev set starts pulling the 96.9 GB / 30-shard `en` train
split as well (`es` train adds another 29.7 GB).

This thesis is training-free — no arm ever reads the train split — so we address
the parquet shards directly and skip ~127 GB of downloads. That matters on a
filesystem sitting at 94% capacity.

Usage
-----
    python scripts/preprocessing/download_voxpopuli.py
    python scripts/preprocessing/download_voxpopuli.py --langs en --splits test
"""

from __future__ import annotations

import argparse
import sys

REPO_ID = "facebook/voxpopuli"

# Single-shard for every dev/test split we use, verified against the repo tree.
# Kept explicit rather than globbed so an upstream re-shard fails loudly here
# instead of silently changing what gets downloaded.
SHARDS = {
    ("en", "validation"): "en/validation-00000-of-00001.parquet",
    ("en", "test"): "en/test-00000-of-00001.parquet",
    ("es", "validation"): "es/validation-00000-of-00001.parquet",
    ("es", "test"): "es/test-00000-of-00001.parquet",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--langs", nargs="+", default=["en", "es"])
    ap.add_argument(
        "--splits",
        nargs="+",
        default=["validation", "test"],
        help="'validation' is the dev set used for all variant selection; "
             "'test' is touched only for final headline numbers.",
    )
    args = ap.parse_args()

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("huggingface_hub missing — activate venv and install it.", file=sys.stderr)
        return 1

    wanted = [
        (lang, split)
        for lang in args.langs
        for split in args.splits
        if (lang, split) in SHARDS
    ]
    if not wanted:
        print(f"No known shards for langs={args.langs} splits={args.splits}", file=sys.stderr)
        print(f"Known: {sorted(SHARDS)}", file=sys.stderr)
        return 1

    for lang, split in wanted:
        path = SHARDS[(lang, split)]
        print(f"[{lang}/{split}] {path}", flush=True)
        local = hf_hub_download(repo_id=REPO_ID, filename=path, repo_type="dataset")
        print(f"  -> {local}", flush=True)

    print(f"\nDone: {len(wanted)} shard(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
