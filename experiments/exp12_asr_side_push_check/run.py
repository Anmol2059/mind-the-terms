"""exp12: does the "push" (biasing) step work at all, measured on the ASR
side only -- Spanish-in, Spanish-out, against EPIC's gold Spanish source
transcript -- with translation and interpreter mediation removed entirely.

Motivation
----------
Every existing measurement of injection quality (TermAcc, COMET-Kiwi delta)
goes through translation AND scores against the English interpreter's
reference. Ch.3 already shows that reference is a genuine confound: even a
perfect literal MT of the true Spanish transcript scores BLEU 3.73 against
it, because professional simultaneous interpretation paraphrases, compresses,
and omits by design (Ch.1, Ch.3). So "did the pushed word end up in the
final output" conflates three separate questions: did Whisper write the
right Spanish word, did NLLB translate it correctly, and did the interpreter
happen to use the same English word. This script isolates the FIRST
question only: does biasing change what Whisper actually writes, checked
directly against EPIC's own gold Spanish transcript (the annotated source,
not ASR output) -- no MT, no COMET, no interpreter reference at all.

A second, real confound found while building this (not previously known):
48% of LLM-proposal's candidate terms (700 checked) have zero token overlap
with the Spanish source transcript at all -- literal English words ("turkey"
for "Turquía"), or malformed underscore-joined phrases ("medio_ambiente").
These get injected into the Spanish Whisper prompt/logit-bias completely
unchanged (`load_glossary_terms` in `score.py` does no translation).
Results are split by whether a term is grounded in the actual Spanish
source (appears as a token there) or not, so this confound is visible
rather than averaged away.

Conditions compared (all against the SAME baseline, no re-decode needed for
that arm -- reused directly from exp01):
  baseline      -- no injection at all (exp01's ASR transcript, reused)
  prompt_only   -- fused_sugd_llm glossary, Whisper initial_prompt
  logit_only    -- fused_sugd_llm glossary, logit bias, weight=1.5 (exp04's
                   fixed-weight condition)

Metric: occurrence-counted term recall (same underlying matcher as TermAcc,
`scripts/common/metrics.term_acc`), but hypothesis=ASR transcript (Spanish)
and reference=gold Spanish source transcript, glossary=Spanish glossary
terms only for this session. English/malformed terms are still injected
(matching what every other experiment in this thesis actually does) but
scored separately, since they cannot possibly register a "hit" against a
Spanish reference by construction.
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
from methods.injection.logit_biasing import transcribe_with_bias  # noqa: E402
from methods.injection.prompt_biasing import build_prompt  # noqa: E402
from scripts.common.metrics import term_acc  # noqa: E402

BASELINE_FILE = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
GLOSSARY_ROOT = REPO_ROOT / "data/glossaries/discovered"
RESULTS_DIR = REPO_ROOT / "experiments/exp12_asr_side_push_check/results"
LOGS_ROOT = REPO_ROOT / "results/logs/exp12_asr_side_push_check"

# Every discovery-method glossary actually reported somewhere in Ch.7,
# with the key its candidate objects use for the term string.
# "llm_proposal" candidates are raw strings, not dicts -- handled separately.
GLOSSARY_KEYS = {
    "sugd": "word", "tfidf": "term", "roundtrip": "word",
    "fused": "term", "fused_sugd_tfidf": "term", "fused_sugd_llm": "term",
    "fused_sugd_llm_roundtrip": "term", "ragm": "term",
    "fused_sugd_llm_grounded": "term",  # exp13: ungrounded-term bugfix retest
    "fused_sugd_gemini": "term", "fused_sugd_claude": "term",  # exp15: new discovery methods
}

LOGIT_WEIGHT = 1.5
TOP_N = 6

_MANIFEST: dict[str, str] | None = None


def audio_path(sid: str) -> str:
    global _MANIFEST
    if _MANIFEST is None:
        pairs = [json.loads(l) for l in (REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl").open()]
        _MANIFEST = {p["source_text_id"]: p["source_media_file"] for p in pairs}
    return _MANIFEST[sid]


def glossary_terms(sid: str, glossary: str) -> list[str]:
    d = json.loads((GLOSSARY_ROOT / glossary / f"{sid}.json").read_text())
    if glossary == "llm_proposal":
        return list(d["candidates"])[:TOP_N]
    key = GLOSSARY_KEYS[glossary]
    return [c[key] for c in d["candidates"]][:TOP_N]


def split_grounded(terms: list[str], source_text: str) -> tuple[list[str], list[str]]:
    """Which candidate terms actually appear as a token in the Spanish source."""
    src_toks = set(_tokens(source_text))
    grounded, ungrounded = [], []
    for t in terms:
        tt = _tokens(t)
        (grounded if tt and any(x in src_toks for x in tt) else ungrounded).append(t)
    return grounded, ungrounded


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--glossary", default="fused_sugd_llm",
                    choices=list(GLOSSARY_KEYS) + ["llm_proposal"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.checkpoint is None:
        suffix = f"_shard{args.shard}of{args.num_shards}" if args.num_shards > 1 else ""
        args.checkpoint = RESULTS_DIR / f".checkpoint_asr_side_{args.glossary}{suffix}.json"

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_log_dir = LOGS_ROOT / timestamp
    run_log_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)
        (run_log_dir / "run.log").write_text("\n".join(log_lines) + "\n")

    from transformers import WhisperProcessor
    processor = WhisperProcessor.from_pretrained("openai/whisper-large-v3")

    all_baseline = [json.loads(l) for l in BASELINE_FILE.open()]
    if args.limit:
        all_baseline = all_baseline[: args.limit]
    baseline = [b for i, b in enumerate(all_baseline) if i % args.num_shards == args.shard]
    log(f"exp12 ASR-side push check: glossary={args.glossary} shard {args.shard}/{args.num_shards}, {len(baseline)}/{len(all_baseline)} sessions")

    records: list[dict] = []
    done: set[str] = set()
    if args.checkpoint.exists():
        records = json.loads(args.checkpoint.read_text())
        done = {r["source_text_id"] for r in records}
        log(f"Resuming: {len(done)} sessions already done")

    t0 = time.time()
    n_run = 0
    for i, base in enumerate(baseline, 1):
        sid = base["source_text_id"]
        if sid in done:
            continue
        gold = base["source_normalized"]
        asr_baseline = base["asr_transcript"]
        terms = glossary_terms(sid, args.glossary)
        grounded, ungrounded = split_grounded(terms, gold)

        prompt = build_prompt(terms, processor.tokenizer)
        asr_prompt = __import__("methods.cascade.whisper_asr", fromlist=["transcribe"]).transcribe(
            audio_path(sid),
            config=__import__("methods.cascade.whisper_asr", fromlist=["WhisperDecodeConfig"]).WhisperDecodeConfig(initial_prompt=prompt),
            device=args.device,
        ) if prompt else asr_baseline

        asr_logit = transcribe_with_bias(audio_path(sid), terms, weights=[LOGIT_WEIGHT] * len(terms), device=args.device) if terms else asr_baseline

        def score(hyp: str, term_list: list[str]) -> dict:
            if not term_list:
                return {"hits": 0, "total": 0, "score": None}
            r = term_acc([gold], [hyp], glossary=term_list)
            return {"hits": r.hits, "total": r.total, "score": r.score}

        rec = {
            "source_text_id": sid,
            "terms_grounded": grounded, "terms_ungrounded": ungrounded,
            "baseline": {"grounded": score(asr_baseline, grounded), "ungrounded": score(asr_baseline, ungrounded)},
            "prompt_only": {"grounded": score(asr_prompt, grounded), "ungrounded": score(asr_prompt, ungrounded)},
            "logit_only": {"grounded": score(asr_logit, grounded), "ungrounded": score(asr_logit, ungrounded)},
        }
        records.append(rec)
        args.checkpoint.write_text(json.dumps(records, ensure_ascii=False))
        n_run += 1
        if i % 10 == 0 or i == len(baseline):
            log(f"  [{i}/{len(baseline)}] {sid} ({(time.time()-t0)/max(n_run,1):.1f}s/session)")

    if args.num_shards > 1:
        log(f"Shard {args.shard}/{args.num_shards} done: {len(records)} sessions -> {args.checkpoint}")
        return 0

    out = RESULTS_DIR / f"asr_side_push_check_{args.glossary}_{timestamp}.json"
    out.write_text(json.dumps({"glossary": args.glossary, "n_sessions": len(records), "records": records}, indent=2, ensure_ascii=False))
    log(f"Written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
