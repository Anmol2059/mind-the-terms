"""exp32: MT-side injection budget and weight sweep.

Motivation
----------
Chapter 7's central finding (MT-side logit biasing raises TermAcc by 6.9-12
points over baseline, Section~ch7-mt-side) was measured at exactly one
operating point: top-6 candidates per session, uniform bias weight 4.0. The
thesis's own ASR-side oracle-ceiling experiment (exp23) swept injection
budget from 0 to 25 terms and found the effect is NOT flat in budget --
recall rises to a peak at an intermediate value and falls away again, an
inverted-U, with the peak at a different point per model. The MT-side result
was never checked for the same sensitivity: is 6.9-12 points the true effect
size, or is it specific to an unswept, arbitrary budget/weight choice?
Chapter 7 section~ch7-mt-side-collapse's own text concedes this directly
("at a six-candidate budget...").

This experiment answers that by sweeping one axis at a time (budget or
weight), holding the other fixed at the thesis's established default
(budget=6, weight=4.0), on the same 126-session evaluation subset, same
fused_sugd_llm glossary, same grounded-TermAcc scoring convention as the
rest of Chapter 7.

Design
------
Reuses the cached, unbiased ASR transcript for the given model (the same
`.checkpoint_inject_<model-tag>_<glossary>.json` files exp29 reads), so this
is MT-only decode: cheap relative to a Whisper pass, no re-transcription.

Candidate selection: unlike exp29 (which biases the raw top-k candidates,
grounded or not), this script explicitly restricts the injection pool to
GROUNDED candidates only (verified present in the session's own gold Spanish
transcript, same criterion as exp22/score_small_base.py), before taking the
top-`budget` of those and translating them. This is a deliberate, disclosed
methodological choice, not a silent change: biasing toward a term that was
never said in the Spanish source can only ever hurt (Section 3.3.5's
ungrounded-candidate finding), so grounding the candidate pool before
ranking is the more defensible convention, and it is the one already used
for the small/base ASR-side ablation (score_small_base.py's `grounded()`
call) that also feeds this chapter's tables.

Collapse detection: a session is flagged as collapsed if any single word
accounts for more than 20% of the MT output's total word count, or appears
more than 15 times outright -- a direct operationalization of "a single
word repeated far past any plausible sentence boundary," the qualitative
description used throughout this chapter for the same failure mode. This
threshold is not the exact one used in the original ad-hoc collapse scans
elsewhere in this chapter (those were not saved as reusable scripts), so
collapse-rate figures from this script should be treated as a consistent,
self-comparable measure across the sweep rather than assumed identical in
absolute terms to Table~ch7-mt-side's own collapse figures.

Per-utterance MT output (both biased and unbiased) is persisted for every
condition, unlike exp29, specifically so a later precision/over-biasing
analysis (does biasing actively degrade output where the target term has no
reference support, not just fail to help) can be run without a further
decode pass.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from methods.cascade.nllb_mt import translate as translate_plain  # noqa: E402
from methods.injection.nllb_logit_biasing import translate_with_bias  # noqa: E402
from methods.eval.normalization import normalize_epic_transcript  # noqa: E402
from scripts.common.metrics import term_acc  # noqa: E402
from methods.graph.term_graph import _tokens  # noqa: E402

RESULTS_DIR = REPO_ROOT / "experiments/exp32_mt_sweep/results"
INJECT_DIR = REPO_ROOT / "experiments/exp04_injection_ablation/results"
BASE01 = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
TERM_CACHE = REPO_ROOT / "data/cache/term_translations_es_en.json"
GLOSSARY_ROOT = REPO_ROOT / "data/glossaries/discovered"

DEFAULT_BUDGET = 6
DEFAULT_WEIGHT = 4.0
N_BOOT = 10000
SEED = 42


def load_refs_and_gold():
    out = {}
    for line in BASE01.open():
        if line.strip():
            d = json.loads(line)
            out[d["source_text_id"]] = (d["reference_normalized"], d["source_normalized"])
    return out


def load_asr_checkpoint(model_tag: str, glossary: str):
    f = INJECT_DIR / f".checkpoint_inject_{model_tag}_{glossary}.json"
    if not f.exists():
        f = INJECT_DIR / f".checkpoint_inject_{model_tag}_fused_sugd_llm.json"
    return {r["source_text_id"]: r for r in json.loads(f.read_text())}


def grounded_en_terms(sid: str, glossary: str, gold_es: str, cache: dict, budget: int) -> list[str]:
    f = GLOSSARY_ROOT / glossary / f"{sid}.json"
    if not f.exists():
        return []
    key = "word" if glossary == "sugd" else "term"
    src = set(_tokens(gold_es))
    out = []
    for c in json.loads(f.read_text()).get("candidates", []):
        t = c.get(key) or c.get("term") or c.get("word")
        if not t:
            continue
        toks = _tokens(t)
        if not toks or not all(x in src for x in toks):
            continue  # not grounded, skip
        en = cache.get(t)
        if en and en not in out:
            out.append(en)
        if len(out) >= budget:
            break
    return out


def is_collapsed(text: str) -> bool:
    words = text.lower().split()
    if len(words) < 10:
        return False
    counts = Counter(words)
    top_word, top_n = counts.most_common(1)[0]
    return top_n > 15 or (top_n / len(words)) > 0.20


def paired_bootstrap(pa, pb, n_boot=N_BOOT, seed=SEED):
    rng = random.Random(seed)
    keys = [k for k in pa if pa[k][1] > 0 or pb[k][1] > 0]
    if not keys:
        return 0.0, 1.0
    def agg(p, ks):
        h = sum(p[k][0] for k in ks); n = sum(p[k][1] for k in ks)
        return h / n if n else 0.0
    obs = agg(pb, keys) - agg(pa, keys)
    d = []
    for _ in range(n_boot):
        s = [keys[rng.randrange(len(keys))] for _ in keys]
        d.append(agg(pb, s) - agg(pa, s))
    d.sort()
    p = (2 * sum(1 for x in d if x <= 0) / n_boot) if obs >= 0 \
        else (2 * sum(1 for x in d if x >= 0) / n_boot)
    return obs, min(p, 1.0)


def run_one(model_tag, glossary, budget, weight, device, limit, checkpoint_suffix):
    refs = load_refs_and_gold()
    asr_ckpt = load_asr_checkpoint(model_tag, glossary)
    cache = json.loads(TERM_CACHE.read_text())
    sids = sorted(set(refs) & set(asr_ckpt))
    if limit:
        sids = sids[:limit]

    ckpt_path = RESULTS_DIR / f".checkpoint_{model_tag}_{glossary}_{checkpoint_suffix}.json"
    records, done = [], set()
    if ckpt_path.exists():
        records = json.loads(ckpt_path.read_text())
        done = {r["source_text_id"] for r in records}
        print(f"  resuming: {len(done)} done", flush=True)

    t0 = time.time()
    for i, sid in enumerate(sids, 1):
        if sid in done:
            continue
        ref_en, gold_es = refs[sid]
        asr_text = asr_ckpt[sid]["baseline"]["asr"]
        en_terms = grounded_en_terms(sid, glossary, gold_es, cache, budget)
        refn = normalize_epic_transcript(ref_en)

        try:
            mt_base = translate_plain(asr_text, device=device)
            mt_bias = translate_with_bias(asr_text, en_terms, uniform_weight=weight,
                                          device=device) if en_terms else mt_base
        except Exception as e:
            print(f"  ! {sid}: {e}", flush=True)
            continue

        r_base = term_acc([refn], [normalize_epic_transcript(mt_base)], en_terms) if en_terms else None
        r_bias = term_acc([refn], [normalize_epic_transcript(mt_bias)], en_terms) if en_terms else None
        records.append({
            "source_text_id": sid, "n_en_terms": len(en_terms),
            "base": {"mt": mt_base, "hits": r_base.hits if r_base else 0,
                     "total": r_base.total if r_base else 0,
                     "collapsed": is_collapsed(mt_base)},
            "bias": {"mt": mt_bias, "hits": r_bias.hits if r_bias else 0,
                     "total": r_bias.total if r_bias else 0,
                     "collapsed": is_collapsed(mt_bias)},
        })
        ckpt_path.write_text(json.dumps(records))
        if i % 15 == 0:
            print(f"  {i}/{len(sids)}  {(time.time()-t0)/60:.1f} min", flush=True)

    per_base = {r["source_text_id"]: (r["base"]["hits"], r["base"]["total"]) for r in records}
    per_bias = {r["source_text_id"]: (r["bias"]["hits"], r["bias"]["total"]) for r in records}
    def tot(per):
        h = sum(v[0] for v in per.values()); n = sum(v[1] for v in per.values())
        return (h / n if n else 0.0), h, n
    base_acc, bh, bn = tot(per_base)
    bias_acc, ih, itot = tot(per_bias)
    delta, p = paired_bootstrap(per_base, per_bias)
    collapse_base = sum(r["base"]["collapsed"] for r in records)
    collapse_bias = sum(r["bias"]["collapsed"] for r in records)

    return {
        "model_tag": model_tag, "glossary": glossary, "budget": budget, "weight": weight,
        "n_sessions": len(records),
        "base_term_acc": base_acc, "base_hits": bh, "base_total": bn,
        "bias_term_acc": bias_acc, "bias_hits": ih, "bias_total": itot,
        "delta": delta, "p": p,
        "collapse_base": collapse_base, "collapse_bias": collapse_bias,
        "collapse_bias_pct": collapse_bias / len(records) * 100 if records else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--glossary", default="fused_sugd_llm")
    ap.add_argument("--sweep", choices=["budget", "weight"], required=True)
    ap.add_argument("--values", required=True, help="comma-separated values for the swept axis")
    ap.add_argument("--fixed-budget", type=int, default=DEFAULT_BUDGET)
    ap.add_argument("--fixed-weight", type=float, default=DEFAULT_WEIGHT)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    values = [float(v) if args.sweep == "weight" else int(v) for v in args.values.split(",")]

    rows = []
    for v in values:
        budget = v if args.sweep == "budget" else args.fixed_budget
        weight = v if args.sweep == "weight" else args.fixed_weight
        suffix = f"{args.sweep}_{v}"
        print(f"\n=== {args.sweep}={v}  (budget={budget}, weight={weight}) ===", flush=True)
        row = run_one(args.model_tag, args.glossary, budget, weight, args.device, args.limit, suffix)
        rows.append(row)
        print(f"  base={row['base_term_acc']:.4f}  bias={row['bias_term_acc']:.4f}  "
              f"delta={row['delta']:+.4f}  p={row['p']:.4f}  "
              f"collapse={row['collapse_bias']}/{row['n_sessions']} "
              f"({row['collapse_bias_pct']:.1f}%)", flush=True)

    out = {"model_tag": args.model_tag, "glossary": args.glossary, "sweep": args.sweep,
           "fixed_budget": args.fixed_budget, "fixed_weight": args.fixed_weight, "rows": rows}
    f = RESULTS_DIR / f"sweep_{args.sweep}_{args.model_tag}_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {f.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
