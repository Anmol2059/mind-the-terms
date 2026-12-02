"""exp40 -- semantic-aware TermAcc for the w=2 headline result, extending
exp14's LLM-judge (never before run on the MT-side result) to the exact
condition the ICASSP paper reports.

Luis's suggestion: exact-match TermAcc may undercount correctness, since
professional interpretation is paraphrase, not literal rendering (Ch.1/3's
own finding). This re-judges every exact-match MISS in both the unbiased
and w=2-biased translations (exp37's saved outputs) with an LLM (Gemini),
asking only "does the output convey this concept in any wording" -- same
prompt, same false-positive-guard design as exp14, applied to BOTH arms of
the same paired comparison instead of one condition in isolation. This
gives a second, less rigid TermAcc delta to report alongside the exact-
match one, and a specific check on whether the exact-match gain is
inflated or deflated by paraphrase.

No GPU needed -- Gemini API calls and CPU-side scoring only.

    python experiments/exp40_llm_judge_w2/run.py --model whisper-large-v3
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from dotenv import load_dotenv  # noqa: E402
load_dotenv(dotenv_path=REPO / ".env")

from scripts.common.metrics import term_acc  # noqa: E402
from methods.eval.normalization import normalize_epic_transcript  # noqa: E402

RESULTS = REPO / "experiments/exp40_llm_judge_w2/results"
R37 = REPO / "experiments/exp37_asr_grounded_w2/results"
JUDGE_MODEL = "gemini-2.5-flash"  # only model confirmed enabled on this GCP project via Vertex

JUDGE_PROMPT = """You are checking whether a machine-translated sentence conveys a specific concept, even if it uses different wording than a literal translation would.

Target concept/term (English): {term}

System's English output (this is a segment from a professional-interpreting-style speech translation; it may be informal, may contain minor disfluencies, and covers whatever the speaker actually said):
"{output}"

Question: does the system's output convey this specific concept anywhere in the sentence, using ANY wording (a synonym, a paraphrase, a different part of speech, an inflected or possessive form) -- not necessarily the exact term?

Respond in EXACTLY this format, two lines, nothing else:
VERDICT: YES or NO
QUOTE: the exact span of the output that conveys it, or NONE if VERDICT is NO
"""


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E34 = _load("exp34_run", REPO / "experiments/exp34_headline_quality_oracle/run.py")
E37 = _load("exp37_run", REPO / "experiments/exp37_asr_grounded_w2/run.py")


def judge(term: str, output: str, client) -> dict:
    prompt = JUDGE_PROMPT.format(term=term, output=output)
    resp = client.models.generate_content(model=JUDGE_MODEL, contents=prompt)
    text = (resp.text or "").strip()
    verdict = "YES" in text.split("\n")[0].upper() if text else False
    quote_line = next((l for l in text.split("\n") if l.upper().startswith("QUOTE")), "")
    quote = quote_line.split(":", 1)[-1].strip() if ":" in quote_line else ""
    if verdict and (not quote or quote.upper() == "NONE"):
        verdict = False  # unsupported YES treated as untrustworthy, not a hit
    return {"verdict": verdict, "quote": quote}


def collect_misses(model: str, sessions: dict, terms: dict, base: dict, biased: dict) -> dict:
    """Per (session, term): exact-match hit/total for both arms."""
    cases = []
    for sid in sorted(set(sessions) & set(terms) & set(base) & set(biased)):
        ref = normalize_epic_transcript(sessions[sid]["reference"])
        hb = normalize_epic_transcript(base[sid])
        ha = normalize_epic_transcript(biased[sid])
        for en_term in terms[sid]:
            r_ref = term_acc([ref], [ref], [en_term])
            _, n = r_ref.per_term.get(en_term, (0, 0))
            if n == 0:
                continue
            rb = term_acc([ref], [hb], [en_term])
            ra = term_acc([ref], [ha], [en_term])
            hb_hits, _ = rb.per_term.get(en_term, (0, n))
            ha_hits, _ = ra.per_term.get(en_term, (0, n))
            cases.append({"session": sid, "term": en_term, "n": n,
                          "hits_before": hb_hits, "hits_after": ha_hits,
                          "hyp_before": hb, "hyp_after": ha, "ref": ref})
    return cases


def _window(text: str, center_frac: float, half: int = 22) -> str:
    """Words[center-half : center+half] around a fractional position in text.

    Long EPIC sessions run to thousands of words; handing an LLM judge the
    ENTIRE session as "the output" makes it easy to find some superficially
    related word anywhere in the document and default to a YES verdict
    without checking it is actually the right part of the sentence -- found
    by hand comparing Gemini's full-document verdicts against a human-style
    windowed read (see run notes, 2026-09-13): several of Gemini's YES
    verdicts quoted text nowhere near the term's real position, including
    one that credited the exact mistranslation ('European People's Party'
    for 'European Parliament') the exact-match miss was correctly flagging.
    Windowing to the analogous local context (same trick as exp30's
    proportional-position localization) removes that failure mode.
    """
    words = text.split()
    n = len(words)
    center = int(center_frac * n)
    lo, hi = max(0, center - half), min(n, center + half)
    return " ".join(words[lo:hi])


def _term_position_frac(ref: str, term: str) -> float:
    ref_words = ref.split()
    term_toks = term.lower().split()
    rl = [w.strip(".,;:!?").lower() for w in ref_words]
    for i in range(len(rl) - len(term_toks) + 1):
        if rl[i:i + len(term_toks)] == term_toks:
            return i / len(ref_words)
    return 0.5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="whisper-large-v3")
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--windowed", action="store_true",
                     help="judge a local context window instead of the full session")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    from google import genai
    client = genai.Client(vertexai=True, project="able-brace-475006-r8", location="global")

    sessions = E34.E28.load_baseline()
    cache = json.loads(E34.TERM_CACHE.read_text())
    _, terms = E37.asr_grounded_terms(args.model, cache)
    base = {r["source_text_id"]: r["asr0_mt0"]["mt"] for r in json.loads(E34.CKPTS[args.model].read_text())}
    biased = json.loads((R37 / f".checkpoint_{args.model}_w2.json").read_text())

    cases = collect_misses(args.model, sessions, terms, base, biased)
    exact_before = sum(c["hits_before"] for c in cases)
    exact_after = sum(c["hits_after"] for c in cases)
    exact_n = sum(c["n"] for c in cases)
    print(f"{len(cases)} scorable term-occurrence cases, {exact_n} total occurrences")
    print(f"exact-match: before {exact_before}/{exact_n}={exact_before/exact_n:.4f}  "
          f"after {exact_after}/{exact_n}={exact_after/exact_n:.4f}")

    # judge every case that's a complete miss (h==0) in EITHER arm
    to_judge = [(c, arm) for c in cases for arm in ("before", "after")
                if c[f"hits_{arm}"] == 0]
    if args.sample:
        to_judge = to_judge[: args.sample]
    print(f"judging {len(to_judge)} complete-miss cases across both arms with {JUDGE_MODEL}...")

    judged = {}
    t0 = time.time()
    for i, (c, arm) in enumerate(to_judge, 1):
        key = (c["session"], c["term"], arm)
        text = c[f"hyp_{arm}"]
        if args.windowed:
            frac = _term_position_frac(c["ref"], c["term"])
            text = _window(text, frac)
        try:
            v = judge(c["term"], text, client)
        except Exception as e:  # noqa: BLE001
            v = {"verdict": False, "quote": f"ERROR: {e}"}
        judged[key] = v
        if i % 25 == 0 or i == len(to_judge):
            print(f"  [{i}/{len(to_judge)}]  {(time.time()-t0)/i:.2f}s/case", flush=True)

    if args.sample:
        for (c, arm), v in zip(to_judge, [judged[(c["session"], c["term"], arm)] for c, arm in to_judge]):
            print(f"  {c['session'][-15:]:<16} {c['term']!r:<20} [{arm}] -> "
                  f"{'RECOVERED' if v['verdict'] else 'still miss'}"
                  f"{'  quote=' + repr(v['quote']) if v['verdict'] else ''}")
        print("\nSMOKE MODE -- inspect before running the full batch (drop --sample).")
        return 0

    sem_before = sem_after = 0
    for c in cases:
        # BUG FIXED 2026-09-14: the previous version collapsed any hits>0
        # (even 1 of n=5) to a boolean, then credited the FULL n occurrences
        # for that truthy case -- silently upgrading every partially-correct
        # case to 100%, inflating both arms toward the ceiling and
        # compressing the delta between them regardless of the judge's real
        # verdicts. A case only needs judging (and only earns credit beyond
        # its own exact hit count) when it was a COMPLETE miss (hits==0).
        if c["hits_before"] > 0:
            credit_b = c["hits_before"]
        else:
            v = judged.get((c["session"], c["term"], "before"))
            credit_b = c["n"] if (v and v["verdict"]) else 0
        if c["hits_after"] > 0:
            credit_a = c["hits_after"]
        else:
            v = judged.get((c["session"], c["term"], "after"))
            credit_a = c["n"] if (v and v["verdict"]) else 0
        sem_before += credit_b
        sem_after += credit_a

    print(f"\nsemantic-aware (LLM judge recovers paraphrased misses):")
    print(f"  before: {sem_before}/{exact_n} = {sem_before/exact_n:.4f}  (exact was {exact_before/exact_n:.4f})")
    print(f"  after:  {sem_after}/{exact_n} = {sem_after/exact_n:.4f}  (exact was {exact_after/exact_n:.4f})")
    print(f"  exact-match delta:     {(exact_after-exact_before)/exact_n:+.4f}")
    print(f"  semantic-aware delta:  {(sem_after-sem_before)/exact_n:+.4f}")

    report = {
        "generated": datetime.now().isoformat(timespec="seconds"), "model": args.model,
        "windowed": args.windowed,
        "n_cases": len(cases), "n_occurrences": exact_n,
        "exact_before": exact_before, "exact_after": exact_after,
        "semantic_before": sem_before, "semantic_after": sem_after,
        "n_judged": len(to_judge),
        "judged": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in judged.items()},
    }
    f = RESULTS / f"llm_judge_w2_{args.model}_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"\nwrote {f.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
