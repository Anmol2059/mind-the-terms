"""exp31 -- LLM-verified contextual term translation and junk filtering.

Two real bugs, found tonight, both fixable the same way
---------------------------------------------------------
1. The word-level translation cache (data/cache/term_translations_es_en.json,
   built by translating each Spanish candidate in isolation) sometimes gives
   the wrong English form for the sentence it actually appears in: "adhesion"
   is cached for "adhesión", but NLLB naturally and correctly produces
   "accession" once the surrounding EU-institutional sentence is visible.
   Biasing toward the cached form can therefore push AGAINST the better,
   contextually correct translation (confirmed directly: C-score for
   "adhesion" was exactly 0.0000 in that exact sentence -- exp30's own gate
   correctly refused to bias it, but for the wrong underlying reason: it
   looks like "biasing doesn't help here" when the real story is "we are
   biasing the wrong word").
2. exp19 already found SUGD proposes function/filler words as "domain
   terms" 18.5% of the time. Tonight's exp26/exp30 both hit the same thing
   from a different angle: "gracias" -> "thank you", "dia" -> "day" pass
   straight through the candidate list and dilute both the C-probe budget
   and the injected glossary with words that were never going to help.

Both are fixed by asking an LLM, once per candidate occurrence, WITH the
real sentence context: is this a genuine domain term, and if so what is
its correct English rendering here (not in isolation). Prototyped
directly on 4 known real cases before running at scale: correctly kept
"adhesion"->"accession" and "Copenhague"->"Copenhagen", correctly dropped
"gracias" and "dia" as non-domain. All four matched by hand-inspection,
not assumed.

Output: one JSON per session with {es_term: {is_domain_term, english,
reason}}, meant to REPLACE the cache-based lookup used throughout
exp29/exp30 for a follow-up, cleaner-glossary run -- not yet wired into
either script, so this is additive, nothing existing changes behaviour
until a caller opts in.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

RESULTS_DIR = REPO / "experiments/exp31_llm_verified_terms/results"
BASE01 = REPO / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
GLOSSARY_ROOT = REPO / "data/glossaries/discovered"
MODEL = "gemini-3.6-flash"
TOP_K = 6

PROMPT = """You are helping a Spanish-to-English speech translation system pick which words to emphasize.

Spanish sentence: "{sent}"
Candidate word/phrase from that sentence: "{term}"

Answer in strict JSON only, no markdown fences:
{{"is_domain_term": true/false, "reason": "<8 words max>", "correct_english_rendering": "<the natural English translation of this term AS USED IN THIS SENTENCE, or null if not a domain term>"}}

is_domain_term should be false for generic filler, greetings, common function words, or anything that isn't specific institutional/technical/proper-noun vocabulary."""


def load_client():
    for line in (REPO / ".env").open():
        if "=" in line and not line.startswith("#"):
            k, v = line.strip().split("=", 1)
            os.environ.setdefault(k, v)
    from google import genai
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def load_sources():
    out = {}
    for line in BASE01.open():
        if line.strip():
            d = json.loads(line)
            out[d["source_text_id"]] = d["source_normalized"]
    return out


def glossary_candidates(sid, glossary, k=TOP_K):
    f = GLOSSARY_ROOT / glossary / f"{sid}.json"
    if not f.exists():
        return []
    key = "word" if glossary == "sugd" else "term"
    out = []
    for c in json.loads(f.read_text()).get("candidates", []):
        t = c.get(key) or c.get("term") or c.get("word")
        if t and t not in out:
            out.append(t)
        if len(out) >= k:
            break
    return out


def parse_json_response(text):
    text = text.strip()
    text = re.sub(r"^```json\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
        return {"is_domain_term": None, "reason": "parse_error", "correct_english_rendering": None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glossary", default="fused_sugd_llm")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.checkpoint is None:
        args.checkpoint = RESULTS_DIR / f".checkpoint_{args.glossary}.json"

    client = load_client()
    sources = load_sources()
    sids = sorted(sources)
    if args.limit:
        sids = sids[: args.limit]

    records, done = {}, set()
    if args.checkpoint.exists():
        records = json.loads(args.checkpoint.read_text())
        done = set(records)
        print(f"resuming: {len(done)} sessions done", flush=True)

    print(f"exp31: glossary={args.glossary} {len(sids)} sessions", flush=True)
    t0 = time.time()
    n_calls = 0
    for i, sid in enumerate(sids, 1):
        if sid in done:
            continue
        source = sources[sid]
        terms = glossary_candidates(sid, args.glossary)
        verdicts = {}
        for term in terms:
            prompt = PROMPT.format(sent=source, term=term)
            try:
                resp = client.models.generate_content(model=MODEL, contents=prompt)
                v = parse_json_response(resp.text)
            except Exception as e:
                v = {"is_domain_term": None, "reason": f"api_error: {e}", "correct_english_rendering": None}
            verdicts[term] = v
            n_calls += 1
        records[sid] = verdicts
        args.checkpoint.write_text(json.dumps(records, ensure_ascii=False))
        if i % 10 == 0:
            el = time.time() - t0
            print(f"  {i}/{len(sids)}  {el/60:.1f} min  {n_calls} API calls", flush=True)

    kept = sum(1 for s in records.values() for v in s.values() if v.get("is_domain_term") is True)
    dropped = sum(1 for s in records.values() for v in s.values() if v.get("is_domain_term") is False)
    errored = sum(1 for s in records.values() for v in s.values() if v.get("is_domain_term") is None)
    print(f"\nkept={kept} dropped={dropped} errored={errored} "
          f"(drop rate {dropped/(kept+dropped+1e-9)*100:.1f}%)")

    f = RESULTS_DIR / f"verified_{args.glossary}_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(records, indent=1, ensure_ascii=False))
    print(f"wrote {f.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
