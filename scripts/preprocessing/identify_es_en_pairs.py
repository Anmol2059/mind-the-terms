"""Identify the ES->EN source/target pairs in EPIC v2.0 and write the fixed
evaluation-subset manifest.

Why this exists (thesis Ch.3 S3.1.2)
-------------------------------------
EPIC v2.0 is genuinely trilingual (EN/IT/ES in both source and target roles),
not laid out as Spanish-source folders paired with English-target folders.
The ES->EN pair set has to be derived from `04_metadata_v2.0/EPIC_v2.0_metadata.json`
(the `sourceText`/`targetText` tables, joined on `source_text_id`), cross-checked
against which transcript/media files actually exist on disk. This is a one-time,
versioned step: every downstream experiment (exp01-exp05) depends on this exact
pair set, so re-running it should be a deliberate, logged action, not something
each experiment re-derives.

What "130 speeches" means precisely
------------------------------------
The metadata has exactly 130 sourceText rows with `source_language == ["spa"]`.
Of those, 126 have a corresponding targetText row with `target_language ==
["eng"]` (4 were interpreted into Italian only, or have no target transcript at
all). This script reports both counts; the *_pairs.jsonl output is the 126-pair
set actually usable for ES->EN evaluation. See the printed summary for the
discrepancy against the thesis's rounded "130 speeches, ~6.3 hours" figure.

Usage
-----
    python scripts/preprocessing/identify_es_en_pairs.py
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA = REPO_ROOT / "datasets/extracted/04_metadata_v2.0/EPIC_v2.0_metadata.json"
DEFAULT_TRANSCRIPTS_DIR = REPO_ROOT / "datasets/extracted/05_transcripts_v2.0"
DEFAULT_RECORDINGS_DIR = REPO_ROOT / "datasets/extracted/06_recordings_v2.0"
DEFAULT_OUT = REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl"


def _langs(value) -> tuple:
    return tuple(value) if isinstance(value, list) else (value,)


def _duration_seconds(hhmmss: str | None) -> float | None:
    if not hhmmss:
        return None
    h, m, s = hhmmss.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


def find_file(directory: Path, filename: str) -> Path | None:
    # Files are nested under source/ or target/ subdirectories per the zip layout.
    for sub in ("source", "target", ""):
        candidate = directory / sub / filename
        if candidate.exists():
            return candidate
    matches = list(directory.rglob(filename))
    return matches[0] if matches else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    ap.add_argument("--transcripts-dir", type=Path, default=DEFAULT_TRANSCRIPTS_DIR)
    ap.add_argument("--recordings-dir", type=Path, default=DEFAULT_RECORDINGS_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument(
        "--require-files",
        action="store_true",
        help="Drop pairs whose transcript/media files aren't found on disk "
             "(off by default so the manifest can be built before the "
             "recordings archive is extracted).",
    )
    args = ap.parse_args()

    if not args.metadata.exists():
        print(f"Metadata not found: {args.metadata}", file=sys.stderr)
        print("Extract datasets/04_metadata_v2.0.zip first.", file=sys.stderr)
        return 1

    meta = json.loads(args.metadata.read_text())
    source_texts = meta["sourceText"]
    target_texts = meta["targetText"]
    events_by_id = {e["event_id"]: e for e in meta["event"]}

    es_sources = [s for s in source_texts if _langs(s["source_language"]) == ("spa",)]
    es_source_ids = {s["source_text_id"] for s in es_sources}

    targets_by_source_id: dict[str, list[dict]] = collections.defaultdict(list)
    for t in target_texts:
        targets_by_source_id[t["source_text_id"]].append(t)

    pairs = []
    no_english_target = []
    seen_target_ids: set[str] = set()

    for s in es_sources:
        sid = s["source_text_id"]
        en_targets = [
            t for t in targets_by_source_id.get(sid, [])
            if _langs(t["target_language"]) == ("eng",)
        ]
        if not en_targets:
            no_english_target.append(sid)
            continue
        # A handful of rows are exact-duplicate metadata entries (same
        # target_text_id repeated) rather than genuinely distinct
        # interpretations; keep the first occurrence only.
        for t in en_targets:
            if t["target_text_id"] in seen_target_ids:
                continue
            seen_target_ids.add(t["target_text_id"])

            src_transcript = find_file(args.transcripts_dir, s["transcript_file_name"])
            src_media = find_file(args.recordings_dir, s["media_file_name"])
            tgt_transcript = find_file(args.transcripts_dir, t["transcript_file_name"])
            tgt_media = find_file(args.recordings_dir, t.get("media_file_name", ""))

            pair = {
                "source_text_id": sid,
                "target_text_id": t["target_text_id"],
                "event_id": s["event_id"],
                "topic_domain": events_by_id.get(s["event_id"], {}).get("topic_domain"),
                "specific_topic": s.get("specific_topic"),
                "source_duration_sec": _duration_seconds(s.get("source_duration")),
                "source_transcript_file": str(src_transcript) if src_transcript else s["transcript_file_name"],
                "source_media_file": str(src_media) if src_media else s["media_file_name"],
                "target_transcript_file": str(tgt_transcript) if tgt_transcript else t["transcript_file_name"],
                "target_media_file": str(tgt_media) if tgt_media else t.get("media_file_name"),
                "files_found": bool(src_transcript and tgt_transcript and src_media),
            }
            if args.require_files and not pair["files_found"]:
                continue
            pairs.append(pair)

    total_sec = sum(p["source_duration_sec"] or 0 for p in pairs)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    missing_files = sum(1 for p in pairs if not p["files_found"])
    print(f"Spanish-source speeches in EPIC v2.0: {len(es_sources)}")
    print(f"  -> without any English target:      {len(no_english_target)}")
    print(f"  -> usable ES->EN pairs:              {len(pairs)}")
    print(f"  -> total source duration:            {total_sec / 3600:.2f} hours")
    print(f"  -> pairs missing transcript/media on disk: {missing_files}")
    print(f"Manifest written to {args.out}")
    if not args.require_files and missing_files:
        print(
            "Re-run with --require-files once datasets/06_recordings_v2.0.zip "
            "is extracted, to drop any pair missing audio.",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
