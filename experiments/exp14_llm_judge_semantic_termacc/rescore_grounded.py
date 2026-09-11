"""exp14 correction: semantic-aware TermAcc restricted to GROUNDED terms.

The bug being fixed
-------------------
exp14 reported semantic-aware TermAcc as (exact_hits + recovered) / exact_total
over the FULL candidate population -- 1934 occurrences for `fused_sugd_llm`,
2234 for `fused_sugd_gemini`. exp22 then showed that population is inflated by
candidates that never appear in the gold Spanish transcript (untranslated
English candidates match the English reference too easily): the honest
denominators are 1190 and 1622. exp14's 0.8899 / 0.9029 therefore inherit
exp22's inflation and are, as reported, wrong.

What this script does
---------------------
Re-derives the semantic figure over the grounded population only. It reuses
exp22's grounded exact hits/total, and re-partitions exp14's own recovered
judge verdicts into grounded and ungrounded, so the numerator and denominator
finally describe the same population. Nothing is re-decoded and nothing is
re-judged -- this is a re-partition of results that already exist.

A recovered case counts toward the grounded numerator iff its English term is
in the session's GROUNDED translated glossary, which is exactly the list exp22
scored (`[en(t) for t in grounded]`).

CPU-only, provided `data/cache/term_translations_es_en.json` is warm. If it is
not, the script prints the exact fill command and exits without writing a
result rather than reporting a partial number.
"""

from __future__ import annotations

import json
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.common import term_translation_cache as ttc  # noqa: E402

RESULTS_DIR = REPO_ROOT / "experiments/exp14_llm_judge_semantic_termacc/results"
BASELINE = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"

# (exp22 condition label, judge result file, glossary dir, case-list key)
CONDITIONS = [
    ("fused_sugd_llm (Ch.7 headline)",
     RESULTS_DIR / "llm_judge_semantic_termacc_2026-08-28_10-17-48.json",
     "fused_sugd_llm", "judged_cases"),
    ("fused_sugd_gemini (exp15 best)",
     RESULTS_DIR / "llm_judge_semantic_termacc_fused_sugd_gemini_2026-08-28_19-51-03.json",
     "fused_sugd_gemini", "judged_miss_cases"),
]


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.casefold())
    return "".join(c for c in s if unicodedata.category(c) != "Mn").strip(".,;:!?¿¡\"'()")


def _grounded_candidates(sid: str, gdir: str, source_tokens: set[str]) -> list[str]:
    """Candidates whose every token appears in the gold Spanish transcript.

    Same criterion as exp12/exp13/exp19/exp20/exp22 -- kept identical here on
    purpose so this correction is comparable to exp22's.
    """
    gp = REPO_ROOT / f"data/glossaries/discovered/{gdir}/{sid}.json"
    if not gp.exists():
        return []
    out = []
    for c in json.loads(gp.read_text())["candidates"]:
        t = c.get("term") or c.get("word")
        if t and all(x in source_tokens for x in _norm(t).split()):
            out.append(t)
    return out


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp22", default=None,
                    help="exp22 grounded_rescore JSON (default: newest)")
    args = ap.parse_args()

    e22_path = Path(args.exp22) if args.exp22 else sorted(
        (REPO_ROOT / "experiments/exp22_grounded_rescore/results").glob("grounded_rescore_*.json"))[-1]
    e22 = {c["condition"]: c for c in json.loads(e22_path.read_text())["conditions"]}
    print(f"exp22 source: {e22_path.name}\n")

    base = {json.loads(l)["source_text_id"]: json.loads(l) for l in BASELINE.open()}

    # ---- pass 1: work out exactly which terms need a translation ----------
    need: list[str] = []
    plans = []
    for label, jpath, gdir, key in CONDITIONS:
        if not jpath.exists():
            print(f"[skip] missing judge result: {jpath.name}")
            continue
        d = json.loads(jpath.read_text())
        recovered = [c for c in d[key] if c["verdict"]]
        per_session = {}
        for c in recovered:
            sid = c["source_text_id"]
            if sid not in base:
                continue
            if sid not in per_session:
                src = set(_norm(x) for x in base[sid]["source_normalized"].split())
                per_session[sid] = _grounded_candidates(sid, gdir, src)
            need.extend(per_session[sid])
        plans.append((label, d, recovered, per_session))

    cache = ttc.load()
    todo = ttc.missing(need, cache)
    if todo:
        print(f"{len(set(need))} distinct grounded candidates needed, {len(todo)} not cached.")
        print("Cache is cold -- this step needs a GPU. Run when one is free:\n")
        print("  venv/bin/python experiments/exp14_llm_judge_semantic_termacc/"
              "fill_translation_cache.py --device cuda:0\n")
        print("Then re-run this script; it is CPU-only once the cache is warm.")
        return 2

    # ---- pass 2: re-partition the recovered verdicts ---------------------
    rows = []
    hdr = f"{'condition':<34}{'reported':>10}{'corrected':>11}{'delta':>9}{'rec_g':>7}{'rec_u':>7}"
    print(hdr)
    print("-" * len(hdr))
    for label, d, recovered, per_session in plans:
        g = e22.get(label)
        if g is None:
            print(f"[skip] {label}: no matching exp22 condition")
            continue
        rec_g = rec_u = 0
        cases_g = cases_u = 0
        for c in recovered:
            sid = c["source_text_id"]
            if sid not in per_session:
                continue
            gloss_en = {cache[t] for t in per_session[sid]}
            if c["term"] in gloss_en:
                rec_g += c["miss_count"]
                cases_g += 1
            else:
                rec_u += c["miss_count"]
                cases_u += 1

        gh, gt = g["hits_grounded"], g["total_grounded"]
        sem_g = (gh + rec_g) / gt
        reported = d["semantic_term_acc"]
        rows.append({
            "condition": label,
            "judge_result": Path(d.get("_file", "")).name or None,
            "semantic_termacc_reported": reported,
            "semantic_termacc_grounded": sem_g,
            "delta": sem_g - reported,
            "exact_termacc_grounded": gh / gt,
            "semantic_lift_over_exact_grounded": sem_g - gh / gt,
            "hits_grounded_exact": gh,
            "total_grounded": gt,
            "recovered_occurrences_grounded": rec_g,
            "recovered_occurrences_ungrounded": rec_u,
            "recovered_cases_grounded": cases_g,
            "recovered_cases_ungrounded": cases_u,
            "reported_numerator": d["semantic_hits"],
            "reported_denominator": d["exact_total"],
        })
        print(f"{label:<34}{reported:>10.4f}{sem_g:>11.4f}{sem_g - reported:>+9.4f}"
              f"{rec_g:>7}{rec_u:>7}")

    if not rows:
        return 1

    print("\nrec_g / rec_u = recovered term occurrences on grounded / ungrounded candidates.")
    for r in rows:
        print(f"\n{r['condition']}")
        print(f"  exact  (grounded): {r['hits_grounded_exact']}/{r['total_grounded']} "
              f"= {r['exact_termacc_grounded']:.4f}")
        print(f"  semantic (grounded): {r['hits_grounded_exact'] + r['recovered_occurrences_grounded']}"
              f"/{r['total_grounded']} = {r['semantic_termacc_grounded']:.4f}")
        print(f"  semantic lift over exact: {r['semantic_lift_over_exact_grounded']:+.4f}")

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = RESULTS_DIR / f"grounded_semantic_termacc_{ts}.json"
    out.write_text(json.dumps({"exp22_source": e22_path.name, "conditions": rows},
                              indent=2, ensure_ascii=False))
    print(f"\nWritten: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
