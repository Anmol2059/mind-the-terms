"""exp13: fix the ungrounded-term bug found in exp12, rebuild the thesis's
headline glossary, and test whether it changes the ASR-side result.

The bug, diagnosed in exp12 (results/tables/exp12_asr_side_push_check.md)
------------------------------------------------------------------------
`load_glossary_terms` (exp02/exp04/exp11's score.py) injects LLM-proposal's
raw candidate strings into the Spanish Whisper prompt/logit-bias with no
translation step. Measured directly: 47% of `fused_sugd_llm`'s candidates
(the thesis's headline configuration) are not the spoken Spanish at all --
literal English words ("turkey" for "Turquia") or malformed underscore-
joined strings ("medio_ambiente"). exp12 found the headline glossary shows
ZERO measurable ASR-side effect from prompt-biasing (delta=0.0000,
p=1.07) -- this script tests whether that null result was in part
produced by this bug diluting/wasting injection budget on unusable terms,
by fixing the bug and rerunning the identical check.

The fix, three cheap steps, no audio re-decode needed for the fix itself
-------------------------------------------------------------------------
For each llm_proposal candidate:
  1. Normalize: replace underscores with spaces ("medio_ambiente" ->
     "medio ambiente"). Many "malformed" candidates are actually correct
     Spanish with underscores where spaces belong -- this alone grounds
     several of them with no translation needed at all.
  2. If still not grounded (no token overlap with the session's real
     Spanish source), translate EN->ES with NLLB (the same frozen model
     already used throughout this pipeline; `methods.routing.roundtrip`'s
     `back_translate`, built earlier this session for round-trip
     consistency, is reused directly here).
  3. If still not grounded after translation, DROP the term rather than
     inject an unusable string -- an LLM-hallucinated candidate that isn't
     recoverable by translation is better left out than force-fed to the
     prompt.

This is deliberately NOT a claim that translation always produces the
exact word the speaker used (it often won't, e.g. "human_rights_defense"
translates to a paraphrase, not the specific phrase in the transcript) --
grounding is checked directly against the real Spanish source after each
step, so a term is only kept if it demonstrably survives, not assumed to.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from methods.discovery.fusion import reciprocal_rank_fusion  # noqa: E402
from methods.graph.term_graph import _tokens  # noqa: E402
from methods.routing.roundtrip import back_translate  # noqa: E402

GLOSSARY_ROOT = REPO_ROOT / "data/glossaries/discovered"
TOP_N = 30


def is_grounded(term: str, source_tokens: set[str]) -> bool:
    tt = _tokens(term)
    return bool(tt) and all(t in source_tokens for t in tt)


def ground_term(term: str, source_tokens: set[str], device: str) -> tuple[str | None, str]:
    """Returns (grounded_form_or_None, how) -- 'how' in {'as-is','despaced','translated','dropped'}."""
    if is_grounded(term, source_tokens):
        return term, "as-is"
    despaced = term.replace("_", " ")
    if despaced != term and is_grounded(despaced, source_tokens):
        return despaced, "despaced"
    translated = back_translate(despaced, device=device).strip().rstrip(".")
    if is_grounded(translated, source_tokens):
        return translated, "translated"
    return None, "dropped"


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    pairs = [json.loads(l) for l in (REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl").open()]
    if args.limit:
        pairs = pairs[: args.limit]

    base = {json.loads(l)["source_text_id"]: json.loads(l)
            for l in (REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl").open()}

    out_dir = GLOSSARY_ROOT / "llm_proposal_grounded"
    out_dir.mkdir(parents=True, exist_ok=True)
    fused_dir = GLOSSARY_ROOT / "fused_sugd_llm_grounded"
    fused_dir.mkdir(parents=True, exist_ok=True)

    stats = {"as-is": 0, "despaced": 0, "translated": 0, "dropped": 0}
    for i, p in enumerate(pairs, 1):
        sid = p["source_text_id"]
        if sid not in base:
            continue
        source_tokens = set(_tokens(base[sid]["source_normalized"]))
        llm = json.loads((GLOSSARY_ROOT / "llm_proposal" / f"{sid}.json").read_text())
        raw_terms = list(llm["candidates"])

        grounded_terms = []
        detail = []
        for t in raw_terms:
            g, how = ground_term(t, source_tokens, args.device)
            stats[how] += 1
            detail.append({"original": t, "grounded": g, "how": how})
            if g:
                grounded_terms.append(g)

        (out_dir / f"{sid}.json").write_text(json.dumps(
            {"source_text_id": sid, "event_id": p.get("event_id"), "specific_topic": p.get("specific_topic"),
             "candidates": grounded_terms, "detail": detail},
            ensure_ascii=False, indent=2,
        ))

        sugd = json.loads((GLOSSARY_ROOT / "sugd" / f"{sid}.json").read_text())
        sugd_words = [c["word"] for c in sugd["candidates"]]
        fused = reciprocal_rank_fusion({"sugd": sugd_words, "llm": grounded_terms})[:TOP_N]
        (fused_dir / f"{sid}.json").write_text(json.dumps(
            {"source_text_id": sid, "event_id": p.get("event_id"), "specific_topic": p.get("specific_topic"),
             "candidates": [{"term": t, "score": s} for t, s in fused]},
            ensure_ascii=False, indent=2,
        ))
        if i % 20 == 0 or i == len(pairs):
            print(f"  [{i}/{len(pairs)}] {sid} stats-so-far={stats}", flush=True)

    print(f"\nDone. {len(pairs)} sessions. Grounding outcome across all llm_proposal candidates: {stats}")
    total = sum(stats.values())
    print(f"  as-is (already Spanish): {stats['as-is']}/{total} ({stats['as-is']/total*100:.0f}%)")
    print(f"  despaced (underscore fix): {stats['despaced']}/{total} ({stats['despaced']/total*100:.0f}%)")
    print(f"  translated EN->ES: {stats['translated']}/{total} ({stats['translated']/total*100:.0f}%)")
    print(f"  dropped (unrecoverable): {stats['dropped']}/{total} ({stats['dropped']/total*100:.0f}%)")
    print(f"Written: {out_dir} and {fused_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
