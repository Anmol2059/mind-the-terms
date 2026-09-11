"""Gemini-based LLM term proposal -- same task as `methods/discovery/llm_proposal`
(Qwen2.5-1.5B), but with a frontier model, to test whether discovery
quality scales with LLM capability. Same prompt task, same output
contract (JSON array of Spanish strings), different model.

Terms are checked for real grounding in the source transcript before
being kept -- see exp12/exp13's diagnosed bug (up to 51% of Qwen's
candidates were English or malformed, injected unmodified). Doing the
same grounding check here, at generation time, means this method starts
clean rather than needing a retrofit.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402
load_dotenv(dotenv_path=REPO_ROOT / ".env")

from methods.graph.term_graph import _tokens  # noqa: E402
from methods.routing.roundtrip import back_translate  # noqa: E402

MODEL_NAME = "gemini-3.6-flash"

_PROMPT_TEMPLATE = """You are assisting a Spanish-to-English interpreter for a European \
Parliament session. Given the session topic and the transcript, list the \
domain-specific, technical, or institutional terms (in SPANISH, as they appear in the \
transcript) that are likely to be important or difficult to render correctly. Focus on \
terms specific to this topic, not common words. Only include terms/phrases that \
literally appear in the transcript text below -- do not invent, translate, or paraphrase. \
Return ONLY a JSON array of strings, lowercase, no explanation.

Topic: {topic}
Transcript: {transcript}

JSON array:"""


def _extract_json_array(text: str) -> list[str]:
    match = re.search(r"\[.*?\]", text, re.DOTALL)
    if not match:
        return []
    try:
        parsed = json.loads(match.group())
        return [str(t).strip().lower() for t in parsed if isinstance(t, (str, int, float)) and str(t).strip()]
    except json.JSONDecodeError:
        return []


def is_grounded(term: str, source_tokens: set[str]) -> bool:
    tt = _tokens(term)
    return bool(tt) and all(t in source_tokens for t in tt)


def propose_terms(topic: str, transcript: str, client, device: str = "cuda") -> list[str]:
    """Propose candidate Spanish terms, grounding-checked (same discipline as exp13)."""
    prompt = _PROMPT_TEMPLATE.format(topic=topic or "unspecified", transcript=transcript)
    resp = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    raw = _extract_json_array(resp.text or "")

    source_tokens = set(_tokens(transcript))
    grounded = []
    for t in raw:
        if is_grounded(t, source_tokens):
            grounded.append(t)
            continue
        despaced = t.replace("_", " ")
        if despaced != t and is_grounded(despaced, source_tokens):
            grounded.append(despaced)
            continue
        translated = back_translate(despaced, device=device).strip().rstrip(".")
        if is_grounded(translated, source_tokens):
            grounded.append(translated)
        # else: dropped, same policy as exp13
    return grounded


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args()

    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    pairs = [json.loads(l) for l in (REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl").open()]
    if args.limit:
        pairs = pairs[: args.limit]
    base = {json.loads(l)["source_text_id"]: json.loads(l)
            for l in (REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl").open()}

    out_dir = REPO_ROOT / "data/glossaries/discovered/gemini_proposal"
    out_dir.mkdir(parents=True, exist_ok=True)

    done = {p.stem for p in out_dir.glob("*.json")}
    t0 = time.time()
    n = 0
    for i, p in enumerate(pairs, 1):
        sid = p["source_text_id"]
        if sid in done or sid not in base:
            continue
        transcript = base[sid]["source_normalized"]
        try:
            terms = propose_terms(p.get("specific_topic", ""), transcript, client, device=args.device)
        except Exception as e:  # noqa: BLE001 - one bad API call must not kill the batch
            print(f"  [{i}] {sid} FAILED: {e}", flush=True)
            terms = []
        (out_dir / f"{sid}.json").write_text(json.dumps(
            {"source_text_id": sid, "event_id": p.get("event_id"), "specific_topic": p.get("specific_topic"),
             "candidates": terms}, ensure_ascii=False, indent=2))
        n += 1
        if i % 10 == 0 or i == len(pairs):
            print(f"  [{i}/{len(pairs)}] {sid} terms={terms} ({(time.time()-t0)/max(n,1):.1f}s/session)", flush=True)

    print(f"Done. Wrote {n} new sessions to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
