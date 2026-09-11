# Dataset: EPIC v2.0

European Parliament Interpreting Corpus, version 2.0. Trilingual corpus of
European Parliament speeches and their simultaneous interpretations,
Zenodo record 13856205, CC BY-NC 4.0. Downloaded to `datasets/` (gitignored,
7.6 GB compressed, 8 files), extracted to `datasets/extracted/` (gitignored,
~17 GB uncompressed). See `docs/architecture.md` for how this fits the
thesis's evaluation protocol, and `scripts/preprocessing/identify_es_en_pairs.py`
for how the numbers below were derived.

## Full corpus (all three languages, both source and target roles)

| | Count |
| --- | --- |
| Events (parliamentary sessions) | 79 |
| Source texts (all languages) | 541 |
| Target (interpreted) texts (all languages) | 1,076 |
| Total source-side duration | 27.57 hours |
| Total target-side (interpreted) duration | 55.22 hours |
| **Combined audio duration** | **~82.8 hours** — matches the corpus documentation's stated 83h36m |

Source-language breakdown (541 source texts): 311 English, 130 Spanish, 100 Italian.
Target-language breakdown (1,076 interpreted texts): 439 Italian, 410 Spanish, 227 English.

## Spanish→English subset (what this thesis actually uses)

Identified by joining `sourceText`/`targetText` in
`04_metadata_v2.0/EPIC_v2.0_metadata.json` on `source_text_id`, filtered to
`source_language == spa` and `target_language == eng`, then cross-checked
against which transcript + media files actually exist on disk. See
`data/eval_subset/es_en_pairs.jsonl` for the full manifest (one JSON object
per pair: source/target text IDs, event ID, topic domain, duration,
resolved file paths).

| | Value |
| --- | --- |
| Spanish-source speeches in the corpus | 130 |
| Spanish-source speeches **with** an English interpretation | **126** |
| Spanish-source speeches with no English target (interpreted into Italian only, or no target recorded) | 4 |
| Total source-side duration, ES→EN pairs | **6.11 hours** (6.29 h if counting all 130 Spanish sources regardless of target language) |
| Distinct parliamentary events represented | 23 |
| Date range | 2004-02-09 to 2004-07-22 |
| Files verified present on disk (transcript + media, both sides) | 126 / 126 |

**Note on the thesis's "130 speeches, ~6.3 hours" figure**: 130 is the count
of Spanish-*source* speeches in the corpus, not the count of usable ES→EN
pairs. Only 126 of those 130 actually have an English-language
interpretation available (4 were interpreted into Italian instead, or have
no target transcript at all). 126 pairs / 6.11 hours is the number this
repo's `data/eval_subset/es_en_pairs.jsonl` manifest actually contains and
what every experiment (`exp01`–`exp05`) should be run against. Worth
reconciling explicitly with the author's Ch.3 §3.1 text — flagged in
`docs/plan.md`.

### Topic domain breakdown (126 ES→EN pairs)

| Topic domain | Count |
| --- | --- |
| Procedure and formalities | 92 |
| Politics | 41 |
| Economics and finance | 15 |
| Agriculture and fisheries | 12 |
| Health | 6 |
| Employment | 4 |

(Sums to more than 126 — a speech can carry more than one topic-domain tag.)
Skewed heavily toward "procedure and formalities," worth keeping in mind for
Ch.9's planned generalization discussion (whether TermAcc gains concentrate
in particular topic areas — see `docs/plan.md`).

## Folder layout after extraction (`datasets/extracted/`)

- `03_documentations_v2.0/` — corpus documentation, full speech list PDF.
- `04_metadata_v2.0/` — `EPIC_v2.0_metadata.json` (source of the stats
  above) and the equivalent `.xlsm`.
- `05_transcripts_v2.0/` — `source/` and `target/` transcript `.txt` files.
  Carries EPIC's annotation conventions (mispronunciation, truncation,
  filled/short/long pause, unintelligible span markers) — must be
  normalized before scoring, see `methods/eval/normalization.py`.
- `06_recordings_v2.0/` — `source/` (.mp4) and `target/` (.wav) audio/video,
  16 GB uncompressed, 1,636 files.
- `07_annotations_v2.0/`, `08_alignments_v2.0/` — annotation and
  sentence-level alignment metadata, not yet used by any script here.

## Re-deriving the manifest

```
source venv/bin/activate
python scripts/preprocessing/identify_es_en_pairs.py --require-files
```

`--require-files` drops any pair missing a transcript or media file on
disk; omit it to build the manifest before `06_recordings_v2.0.zip` is
extracted (paths just won't resolve to real files yet).
