"""exp14: does exact-match TermAcc undercount real correctness, given
professional interpreters routinely paraphrase (Ch.1/Ch.3's own finding)?

Motivation
----------
This thesis's central metric, TermAcc, is occurrence-counted EXACT-STRING
recall of a glossary term in the MT output against the interpreter
reference (methods/eval/term_acc.py, scripts/common/metrics.py). Chapter 3
already proves the interpreter reference is a mediated, paraphrased
rendering, not a literal translation: a perfect literal MT of the true
Spanish transcript scores BLEU 3.73 against it. An exact-match metric
scored against a paraphrased reference will register a "miss" whenever the
system conveys the right concept with different wording -- which Ch.3's
own methodology argument says should be common, not rare.

This experiment re-judges every exact-match MISS from the thesis's actual
best downstream configuration (SUGD+LLM fusion + ranking + dynamic
injection, Ch.7 Section 7.4.4) using an LLM judge (Gemini), asking a
single, narrow question per case: did the system's English output convey
this specific term/concept, using different wording, well enough that a
human evaluator would count it correct? No new ASR or MT decoding is
needed -- every output being judged already exists in this repo's results.

Design choices, stated so the metric doesn't quietly become unfalsifiable
---------------------------------------------------------------------------
- The judge sees ONLY the system's full sentence output and the target
  term (in English) -- NOT the interpreter's reference sentence. This is
  deliberate: the question is "did the system's own output convey this
  concept," not "does the system's output resemble the interpreter's
  specific phrasing," which would just be a fuzzier version of the same
  reference-matching problem this experiment exists to get around.
- The prompt requires the judge to quote the specific span of the output
  it is basing its verdict on, or say NONE. A verdict with no supporting
  quote is treated as a probable hallucinated "yes," not a hit.
- A held-out sample of judgments is printed for manual inspection before
  the full batch is trusted, mirroring this session's smoke-test-before-
  scale-up convention throughout the night.
- This does NOT replace TermAcc as the thesis's metric. It reports a
  second, complementary number (semantic-aware TermAcc) alongside the
  original, exactly as Luis's own real-time-interpreting suggestion (an
  LLM checking for errors and offering paraphrases) already anticipated,
  and states plainly that an LLM judge is itself an imperfect,
  unvalidated-against-humans measurement, not a ground truth.

Usage
-----
    python experiments/exp14_llm_judge_semantic_termacc/run.py --sample 20   # smoke: print judgments for manual review
    python experiments/exp14_llm_judge_semantic_termacc/run.py               # full run over every miss
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402
load_dotenv(dotenv_path=REPO_ROOT / ".env")

from methods.cascade.nllb_mt import translate  # noqa: E402
from scripts.common.metrics import term_acc  # noqa: E402

BASELINE_FILE = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
RESULTS_DIR = REPO_ROOT / "experiments/exp14_llm_judge_semantic_termacc/results"

# Both conditions this script has been run against so far, keyed by the
# --condition flag. Add a new entry here rather than hand-editing paths
# when pointing this at a different scored result.
CONDITIONS = {
    "fused_sugd_llm": {
        "result": REPO_ROOT / "experiments/exp04_injection_ablation/results/dynamic_fused_sugd_llm_tau0.01_beta100.0_2026-08-25_02-46-06.json",
        "glossary_dir": REPO_ROOT / "data/glossaries/discovered/fused_sugd_llm",
    },
    "fused_sugd_gemini": {
        "result": REPO_ROOT / "experiments/exp04_injection_ablation/results/dynamic_fused_sugd_gemini_tau0.01_beta100.0_2026-08-28_11-07-04.json",
        "glossary_dir": REPO_ROOT / "data/glossaries/discovered/fused_sugd_gemini",
    },
}

JUDGE_MODEL = "gemini-3.6-flash"

JUDGE_PROMPT = """You are checking whether a machine-translated sentence conveys a specific concept, even if it uses different wording than a literal translation would.

Target concept/term (English): {term}

System's English output (this is a segment from a professional-interpreting-style speech translation; it may be informal, may contain minor disfluencies, and covers whatever the speaker actually said):
"{output}"

Question: does the system's output convey this specific concept anywhere in the sentence, using ANY wording (a synonym, a paraphrase, a different part of speech, an inflected or possessive form) -- not necessarily the exact term?

Respond in EXACTLY this format, two lines, nothing else:
VERDICT: YES or NO
QUOTE: the exact span of the output that conveys it, or NONE if VERDICT is NO
"""

FALSE_POSITIVE_PROMPT = """You are checking whether an exact-string term match in a machine-translated sentence is a genuine, semantically correct use of that term, or a coincidental / out-of-context / degenerate occurrence (e.g. from a repetition loop, or the word appearing but referring to something else).

Target term (English): {term}

System's English output:
"{output}"

Question: in this output, is "{term}" used in a way that is semantically appropriate to the sentence -- i.e. a genuine, correct occurrence, not a coincidental or garbled one?

Respond in EXACTLY this format, two lines, nothing else:
VERDICT: GENUINE or COINCIDENTAL
REASON: one short phrase
"""


def load_glossary_terms_en(glossary_dir: Path, sid: str, cache: dict[str, str], device: str) -> list[str]:
    d = json.loads((glossary_dir / f"{sid}.json").read_text())
    out = []
    for c in d["candidates"]:
        t = c["term"]
        if t not in cache:
            cache[t] = translate(t, device=device).strip().rstrip(".").lower()
        out.append(cache[t])
    return out


def judge_miss(term: str, output: str, client) -> dict:
    prompt = JUDGE_PROMPT.format(term=term, output=output)
    resp = client.models.generate_content(model=JUDGE_MODEL, contents=prompt)
    text = (resp.text or "").strip()
    verdict = "YES" in text.split("\n")[0].upper() if text else False
    quote_line = next((l for l in text.split("\n") if l.upper().startswith("QUOTE")), "")
    quote = quote_line.split(":", 1)[-1].strip() if ":" in quote_line else ""
    # A YES with no real quote is treated as untrustworthy, not a hit --
    # see module docstring.
    if verdict and (not quote or quote.upper() == "NONE"):
        verdict = False
    return {"verdict": verdict, "quote": quote, "raw": text}


def judge_false_positive(term: str, output: str, client) -> dict:
    """Is an exact-match HIT a genuine, semantically appropriate occurrence,
    or a coincidental/degenerate one (see FALSE_POSITIVE_PROMPT)?
    """
    prompt = FALSE_POSITIVE_PROMPT.format(term=term, output=output)
    resp = client.models.generate_content(model=JUDGE_MODEL, contents=prompt)
    text = (resp.text or "").strip()
    genuine = "GENUINE" in text.split("\n")[0].upper() if text else True  # default to trusting the hit
    reason_line = next((l for l in text.split("\n") if l.upper().startswith("REASON")), "")
    reason = reason_line.split(":", 1)[-1].strip() if ":" in reason_line else ""
    return {"genuine": genuine, "reason": reason, "raw": text}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--condition", choices=list(CONDITIONS), default="fused_sugd_llm")
    ap.add_argument("--sample", type=int, default=None, help="Smoke mode: judge only this many misses and print them for review.")
    ap.add_argument("--limit-sessions", type=int, default=None)
    ap.add_argument("--check-false-positives", type=int, default=0,
                    help="Also judge this many exact-match HITS (random sample) for genuineness, "
                         "to check whether exact-match is itself over-counting coincidental matches.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cond = CONDITIONS[args.condition]
    DYNAMIC_RESULT, GLOSSARY_DIR = cond["result"], cond["glossary_dir"]

    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    baseline = {json.loads(l)["source_text_id"]: json.loads(l) for l in BASELINE_FILE.open()}
    dynamic = json.loads(DYNAMIC_RESULT.read_text())
    per_utt = dynamic["per_utterance"]
    if args.limit_sessions:
        per_utt = per_utt[: args.limit_sessions]

    cache: dict[str, str] = {}
    misses: list[dict] = []
    hits: list[dict] = []
    exact_hits = 0
    exact_total = 0

    for u in per_utt:
        sid = u["source_text_id"]
        ref = baseline[sid]["reference_normalized"]
        hyp = u["mt_output"]
        terms_en = load_glossary_terms_en(GLOSSARY_DIR, sid, cache, args.device)
        result = term_acc([ref], [hyp], glossary=terms_en)
        exact_hits += result.hits
        exact_total += result.total
        for term, (h, n) in result.per_term.items():
            # Genuine COMPLETE misses only (h==0): the term never appears
            # in the output at all. A partial miss (0<h<n) means the term
            # DOES appear, just fewer times than in the reference -- that
            # is an occurrence-frequency question, not a "did the system
            # convey this concept" question, and an LLM judge reading a
            # single output sentence has no way to know how many times a
            # concept "should" have been mentioned. Confirmed directly by
            # inspection before trusting this: several partial-miss cases
            # had the exact term string present verbatim in the output
            # (e.g. term="meeting", h=1, n=2, output literally contains
            # "meeting") -- judging those would inflate the recovered-hit
            # rate on a population that was never really "missed."
            if h == 0:
                misses.append({"source_text_id": sid, "term": term, "mt_output": hyp,
                               "reference": ref, "miss_count": n})
            if h > 0:
                hits.append({"source_text_id": sid, "term": term, "mt_output": hyp,
                             "reference": ref, "hit_count": h})

    print(f"Condition: {args.condition}")
    print(f"Loaded {len(per_utt)} sessions. Exact-match TermAcc = {exact_hits}/{exact_total} = {exact_hits/exact_total:.4f}")
    print(f"{len(misses)} distinct (session, term) miss cases to judge "
          f"({sum(m['miss_count'] for m in misses)} total missed occurrences)")

    to_judge = misses[: args.sample] if args.sample else misses
    print(f"Judging {len(to_judge)} miss cases with {JUDGE_MODEL}...")

    judged = []
    t0 = time.time()
    for i, m in enumerate(to_judge, 1):
        try:
            v = judge_miss(m["term"], m["mt_output"], client)
        except Exception as e:  # noqa: BLE001 - one bad API call must not kill the batch
            v = {"verdict": False, "quote": "", "raw": f"ERROR: {e}"}
        judged.append({**m, **v})
        if args.sample or i % 25 == 0 or i == len(to_judge):
            print(f"  [{i}/{len(to_judge)}] {m['source_text_id']} term={m['term']!r} "
                  f"-> {'HIT' if v['verdict'] else 'still miss'}"
                  f"{'  quote=' + repr(v['quote']) if v['verdict'] else ''}"
                  f" ({(time.time()-t0)/i:.2f}s/case)")

    if args.sample:
        print("\nSMOKE MODE -- inspect the judgments above before running the full batch.")
        return 0

    recovered = sum(1 for j in judged if j["verdict"])
    recovered_occurrences = sum(j["miss_count"] for j in judged if j["verdict"])

    fp_judged: list[dict] = []
    n_coincidental = 0
    n_coincidental_occurrences = 0
    if args.check_false_positives:
        import random
        rng = random.Random(args.seed)
        fp_sample = rng.sample(hits, min(args.check_false_positives, len(hits)))
        print(f"\nChecking {len(fp_sample)} exact-match HITS for genuineness (out of {len(hits)} distinct hit cases)...")
        t1 = time.time()
        for i, m in enumerate(fp_sample, 1):
            try:
                v = judge_false_positive(m["term"], m["mt_output"], client)
            except Exception as e:  # noqa: BLE001
                v = {"genuine": True, "reason": f"ERROR: {e}", "raw": ""}
            fp_judged.append({**m, **v})
            if not v["genuine"]:
                n_coincidental += 1
                n_coincidental_occurrences += m["hit_count"]
            if i % 25 == 0 or i == len(fp_sample):
                print(f"  [{i}/{len(fp_sample)}] {m['source_text_id']} term={m['term']!r} "
                      f"-> {'GENUINE' if v['genuine'] else 'COINCIDENTAL (' + v['reason'] + ')'} "
                      f"({(time.time()-t1)/i:.2f}s/case)")
        # Extrapolate the sampled coincidental rate to the full hit population,
        # exactly as a stratified estimate -- stated as an estimate, not a
        # recount, since only a sample was checked.
        coincidental_rate = n_coincidental_occurrences / sum(m["hit_count"] for m in fp_sample) if fp_sample else 0.0
        estimated_coincidental_total = round(coincidental_rate * exact_hits)
    else:
        coincidental_rate = 0.0
        estimated_coincidental_total = 0

    semantic_hits = exact_hits + recovered_occurrences - estimated_coincidental_total
    print(f"\nRESULT: {recovered}/{len(judged)} miss cases ({recovered_occurrences} occurrences) "
          f"judged as semantically correct by the LLM judge.")
    if args.check_false_positives:
        print(f"        {n_coincidental}/{len(fp_judged)} sampled hits judged coincidental "
              f"({coincidental_rate*100:.1f}% estimated rate, ~{estimated_coincidental_total} "
              f"occurrences extrapolated across all {exact_hits} exact hits)")
    print(f"Exact-match TermAcc:    {exact_hits}/{exact_total} = {exact_hits/exact_total:.4f}")
    print(f"Semantic-aware TermAcc: {semantic_hits}/{exact_total} = {semantic_hits/exact_total:.4f}"
          f"{'  (miss-recovery only, false positives not checked)' if not args.check_false_positives else '  (miss-recovery minus estimated false positives)'}")

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = RESULTS_DIR / f"llm_judge_semantic_termacc_{args.condition}_{ts}.json"
    out.write_text(json.dumps({
        "condition": args.condition,
        "judge_model": JUDGE_MODEL,
        "exact_hits": exact_hits, "exact_total": exact_total, "exact_term_acc": exact_hits / exact_total,
        "n_miss_cases_judged": len(judged), "n_recovered_cases": recovered,
        "n_recovered_occurrences": recovered_occurrences,
        "n_hit_cases_total": len(hits),
        "n_hit_cases_checked_for_false_positives": len(fp_judged),
        "n_coincidental_sampled": n_coincidental,
        "coincidental_rate_estimate": coincidental_rate,
        "estimated_coincidental_occurrences_total": estimated_coincidental_total,
        "semantic_hits": semantic_hits, "semantic_term_acc": semantic_hits / exact_total,
        "judged_miss_cases": judged,
        "judged_hit_cases_sample": fp_judged,
    }, indent=2, ensure_ascii=False))
    print(f"Written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
