"""exp06 -- Does discovery reflect real interpreting difficulty, or just
Whisper's opinion of the Spanish source? (not one of the 5 planned
experiments; added 2026-08-25 to test an angle nothing else in this repo
touches).

Every experiment so far runs discovery (SUGD/TF-IDF/LLM-proposal) on the
Spanish SOURCE speaker's audio only -- the human interpreter's own English
audio is used exclusively as a scoring reference (BLEU/chrF/COMET-DA),
never as discovery input. This experiment asks a genuinely independent
question: does SUGD's uncertainty signal, applied directly to the human
interpreter's own real-time English delivery, disagree/hesitate on the
same terms our source-side discovery already flagged as hard? If SUGD's
hypothesis is right (uncertain decoding tracks genuine difficulty, not
just Whisper-on-Spanish quirks), a human interpreter's own delivery
should show elevated uncertainty on terms overlapping with the
source-discovered glossary, more than chance.

Method
------
For each session: reuse the already-computed source-side SUGD candidates
(`data/glossaries/discovered/sugd/{sid}.json`), translate each candidate
word to English via NLLB (same per-term translation approach already used
in `exp02_discovery_fusion/score.py`'s TermAcc scoring), then run SUGD's
own `discover()` function -- completely unmodified except for a new
`language` parameter -- directly on the interpreter's target-side audio
(`target_media_file`, English). Compare the two candidate lists via exact
(lowercased) word overlap, and compute how much rank-weighted overlap
exceeds what a random glossary of the same size would achieve against the
interpreter-audio candidates (chance baseline: shuffle-and-recompute).

Usage
-----
    python experiments/exp06_interpreter_discovery/run.py --device cuda:0 --limit 30
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from methods.cascade.nllb_mt import translate  # noqa: E402
from methods.discovery.sugd.sugd import discover  # noqa: E402
from methods.discovery.sugd.sugd import _STOPWORDS_EN  # noqa: E402

MANIFEST = REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl"
SUGD_GLOSSARY_DIR = REPO_ROOT / "data/glossaries/discovered/sugd"
RESULTS_DIR = REPO_ROOT / "experiments/exp06_interpreter_discovery/results"
TOP_N_SOURCE = 10   # how many source-discovered candidates to translate/compare
TOP_N_TARGET = 20   # how many interpreter-audio candidates SUGD returns per session
RNG_SEED = 42


def normalize(word: str) -> str:
    return word.strip().lower().rstrip(".,;:!?")


def content_words(text: str) -> set[str]:
    """Words from a (possibly multi-word) translation, minus function words.

    NLLB translates an isolated single word as a mini-sentence, not a
    glossary term -- "cámara" -> "the camera", "gracias" -> "thank you" --
    so single-string exact-match against SUGD's single-word interpreter
    candidates would systematically undercount real overlap. Comparing at
    the content-word level is the fair version of the same question.
    """
    words = {normalize(w) for w in text.split()}
    return {w for w in words if len(w) >= 3 and w not in _STOPWORDS_EN}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.checkpoint or RESULTS_DIR / f".checkpoint_shard{args.shard}of{args.num_shards}.json"

    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    pairs = [json.loads(l) for l in MANIFEST.open()]
    if args.limit:
        pairs = pairs[: args.limit]
    pairs = [p for i, p in enumerate(pairs) if i % args.num_shards == args.shard]
    log(f"shard {args.shard}/{args.num_shards}: {len(pairs)} sessions")

    per_session: list[dict] = []
    done_sids: set[str] = set()
    if checkpoint_path.exists():
        per_session = json.loads(checkpoint_path.read_text())
        done_sids = {r["source_text_id"] for r in per_session}
        log(f"resuming from checkpoint: {len(done_sids)}/{len(pairs)} sessions already done")

    rng = random.Random(RNG_SEED)
    term_translation_cache: dict[str, str] = {}

    for i, p in enumerate(pairs, 1):
        sid = p["source_text_id"]
        if sid in done_sids:
            continue

        glossary_path = SUGD_GLOSSARY_DIR / f"{sid}.json"
        if not glossary_path.exists():
            log(f"[{i}/{len(pairs)}] {sid}: no source-side SUGD glossary, skipping")
            continue
        source_candidates = json.loads(glossary_path.read_text())["candidates"][:TOP_N_SOURCE]
        source_words_es = [c["word"] for c in source_candidates]

        source_words_en = []
        for w in source_words_es:
            if w not in term_translation_cache:
                term_translation_cache[w] = normalize(translate(w, device=args.device))
            source_words_en.append(term_translation_cache[w])

        target_audio = p["target_media_file"]
        t0 = time.time()
        try:
            interpreter_candidates = discover(target_audio, device=args.device, top_n=TOP_N_TARGET, language="en")
        except Exception as e:  # noqa: BLE001 -- log and skip, don't kill the whole shard on one bad file
            log(f"[{i}/{len(pairs)}] {sid}: ERROR running SUGD on interpreter audio: {e}")
            continue
        elapsed = time.time() - t0

        interpreter_words = [normalize(c.word) for c in interpreter_candidates]
        interpreter_word_set = set(interpreter_words)

        # Union of content words across all translated source candidates
        # (a source term's translation can be multi-word; see content_words()).
        source_content_set: set[str] = set()
        for phrase in source_words_en:
            source_content_set |= content_words(phrase)

        overlap = sorted(source_content_set & interpreter_word_set)

        # Chance baseline: how many hits would a same-size random sample of
        # this session's own interpreter-output vocabulary (word-frequency-
        # matched, not drawn from unrelated text) achieve against the same
        # interpreter_word_set, averaged over 200 draws.
        interpreter_transcript = Path(p["target_transcript_file"]).read_text(encoding="utf-8", errors="ignore")
        vocab = list({normalize(w) for w in interpreter_transcript.split() if len(w) >= 3} - _STOPWORDS_EN)
        chance_hits = []
        n_query = len(source_content_set)
        if vocab and n_query:
            for _ in range(200):
                sample = rng.sample(vocab, min(n_query, len(vocab)))
                chance_hits.append(sum(1 for w in sample if w in interpreter_word_set))
        chance_mean = sum(chance_hits) / len(chance_hits) if chance_hits else 0.0

        record = {
            "source_text_id": sid,
            "source_words_es": source_words_es,
            "source_words_en": source_words_en,
            "source_content_words": sorted(source_content_set),
            "interpreter_words": interpreter_words,
            "overlap": overlap,
            "n_overlap": len(overlap),
            "n_queried": n_query,
            "chance_mean_overlap": chance_mean,
            "elapsed_sec": elapsed,
        }
        per_session.append(record)
        checkpoint_path.write_text(json.dumps(per_session, ensure_ascii=False))

        if i % 5 == 0 or i == len(pairs):
            log(f"[{i}/{len(pairs)}] {sid}: {len(overlap)}/{len(source_words_en)} overlap "
                f"(chance {chance_mean:.2f}), {elapsed:.0f}s")

    total_overlap = sum(r["n_overlap"] for r in per_session)
    total_queried = sum(r["n_queried"] for r in per_session)
    total_chance = sum(r["chance_mean_overlap"] for r in per_session)
    log(f"\n=== RESULT (shard {args.shard}/{args.num_shards}, {len(per_session)} sessions) ===")
    log(f"Real overlap: {total_overlap}/{total_queried} ({total_overlap/total_queried:.3f})" if total_queried else "no data")
    log(f"Chance-baseline overlap (expected): {total_chance:.1f}/{total_queried} ({total_chance/total_queried:.3f})" if total_queried else "")

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_path = RESULTS_DIR / f"interpreter_discovery_shard{args.shard}of{args.num_shards}_{timestamp}.json"
    out_path.write_text(json.dumps({
        "n_sessions": len(per_session),
        "total_overlap": total_overlap,
        "total_queried": total_queried,
        "total_chance_overlap": total_chance,
        "per_session": per_session,
    }, indent=2, ensure_ascii=False))
    log(f"Written: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
