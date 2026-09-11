"""exp12 on a WEAKER ASR model -- the cheapest decisive diagnostic in the plan.

Why this variant exists
-----------------------
exp12 on `whisper-large-v3` found the wall that explains most of this thesis's
negative results: baseline ASR is already correct on 92-99% of the terms the
discovery stage proposes, so injection has essentially nothing to recover
(delta = 0.0000, p = 1.07). exp28 later showed the same thing end-to-end --
no adapted condition beats the unadapted baseline on a fair comparison.

But every one of those measurements was taken on the single strongest model
in the Whisper family, which is precisely the regime structurally guaranteed
to show nothing. exp21 established that the confidence-signal ranking itself
inverts with model scale, so "no headroom" is not safe to assume off large-v3.
This runs the identical check on `whisper-small` (10.2% WER) and
`whisper-base` (23.3% WER), where real recognition errors are 4x and 9x more
common, and asks directly: **does the already-correct wall exist here too?**

If baseline accuracy on the proposed terms is materially below large-v3's
95.7%, injection has room to work and the whole pipeline deserves a rerun on
a weaker model (plan items 01/02/04/07). If it is still 92-99%, the wall is
not a property of large-v3 and the negative result is general.

Design notes
------------
Self-contained by construction: it does NOT reuse exp01's large-v3 baseline
JSONL. All three arms (no injection, prompt-only, logit-only) are decoded
through the same `methods/injection/small_model_apply.transcribe_with_plan`
code path on the same checkpoint, so a backend or model difference cannot
masquerade as an injection effect -- the confound `gen_baseline.py`'s
docstring warns about for the LoRA arms.

Scoring is occurrence-counted recall against EPIC's own gold SPANISH
transcript. No translation, no COMET, no interpreter reference anywhere: this
isolates the recognition question only, exactly as the original exp12 does.
Grounded/ungrounded candidates are reported separately (exp22's correction).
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

from methods.graph.term_graph import _tokens  # noqa: E402
from methods.injection.small_model_apply import transcribe_with_plan  # noqa: E402
from scripts.common.metrics import term_acc  # noqa: E402

RESULTS_DIR = REPO_ROOT / "experiments/exp12_asr_side_push_check/results"
PAIRS = REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl"
# EPIC's own gold Spanish transcripts, already normalised. Taken from exp01's
# per-utterance dump purely because that is where the normalised text is
# cached; the field is the human transcript, not ASR output, so it is
# model-independent and reusing it introduces no large-v3 dependency.
GOLD_SRC = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
GLOSSARY_ROOT = REPO_ROOT / "data/glossaries/discovered"
LOGIT_WEIGHT = 1.5
TOP_K = 6
N_BOOT = 10000
SEED = 42

# candidate key per glossary dir, mirroring exp12/exp22
GLOSSARY_KEYS = {
    "fused_sugd_llm": "term", "fused": "term", "sugd": "word",
    "ragm": "term", "tfidf": "term", "llm_proposal": "term",
    "fused_sugd_gemini": "term", "fused_sugd_claude": "term",
    "fused_sugd_llm_roundtrip": "term",
}


def audio_path(sid: str) -> str:
    for line in PAIRS.open():
        d = json.loads(line)
        if d["source_text_id"] == sid:
            return d.get("source_media_file") or d.get("source_audio_file")
    raise KeyError(sid)


def load_gold():
    """source_text_id -> normalised gold Spanish transcript."""
    out = {}
    for line in GOLD_SRC.open():
        if line.strip():
            d = json.loads(line)
            out[d["source_text_id"]] = d["source_normalized"]
    return out


def load_pairs(limit=None):
    rows = [json.loads(l) for l in PAIRS.open() if l.strip()]
    return rows[:limit] if limit else rows


def glossary_terms(sid: str, glossary: str, k: int = TOP_K) -> list[str]:
    f = GLOSSARY_ROOT / glossary / f"{sid}.json"
    if not f.exists():
        return []
    key = GLOSSARY_KEYS.get(glossary, "term")
    out = []
    for c in json.loads(f.read_text()).get("candidates", []):
        t = c.get(key) or c.get("term") or c.get("word")
        if t:
            out.append(t)
        if len(out) >= k:
            break
    return out


def split_grounded(terms, source_text):
    src = set(_tokens(source_text))
    g, u = [], []
    for t in terms:
        tt = _tokens(t)
        (g if tt and any(x in src for x in tt) else u).append(t)
    return g, u


def paired_bootstrap(per_a, per_b, n_boot=N_BOOT, seed=SEED):
    rng = random.Random(seed)
    keys = [k for k in per_a if per_a[k][1] > 0 or per_b[k][1] > 0]
    if not keys:
        return 0.0, 1.0, (0.0, 0.0)
    def agg(per, ks):
        h = sum(per[k][0] for k in ks); n = sum(per[k][1] for k in ks)
        return h / n if n else 0.0
    obs = agg(per_b, keys) - agg(per_a, keys)
    diffs = []
    for _ in range(n_boot):
        s = [keys[rng.randrange(len(keys))] for _ in keys]
        diffs.append(agg(per_b, s) - agg(per_a, s))
    diffs.sort()
    lo, hi = diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot)]
    p = (2 * sum(1 for d in diffs if d <= 0) / n_boot) if obs >= 0 \
        else (2 * sum(1 for d in diffs if d >= 0) / n_boot)
    return obs, min(p, 1.0), (lo, hi)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    help="e.g. openai/whisper-small, openai/whisper-base")
    ap.add_argument("--glossary", default="fused_sugd_llm",
                    choices=sorted(GLOSSARY_KEYS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = args.model.split("/")[-1]
    if args.checkpoint is None:
        args.checkpoint = RESULTS_DIR / f".checkpoint_asrside_{tag}_{args.glossary}.json"

    gold_by_sid = load_gold()
    rows = [r for r in load_pairs() if r["source_text_id"] in gold_by_sid]
    if args.limit:
        rows = rows[: args.limit]
    records, done = [], set()
    if args.checkpoint.exists():
        records = json.loads(args.checkpoint.read_text())
        done = {r["source_text_id"] for r in records}
        print(f"resuming: {len(done)} sessions already done", flush=True)

    print(f"exp12-small/base: model={args.model} glossary={args.glossary} "
          f"{len(rows)} sessions", flush=True)
    t0 = time.time()
    for i, row in enumerate(rows, 1):
        sid = row["source_text_id"]
        if sid in done:
            continue
        gold = gold_by_sid.get(sid, "")
        if not gold:
            continue
        terms = glossary_terms(sid, args.glossary)
        grounded, ungrounded = split_grounded(terms, gold)
        ap_ = audio_path(sid)

        try:
            base = transcribe_with_plan(ap_, args.model, [], [], [], device=args.device)
            prom = transcribe_with_plan(ap_, args.model, terms, [], [], device=args.device) if terms else base
            logi = transcribe_with_plan(ap_, args.model, [], terms,
                                        [LOGIT_WEIGHT] * len(terms), device=args.device) if terms else base
        except Exception as e:
            print(f"  ! {sid}: {e}", flush=True)
            continue

        def sc(hyp, tl):
            if not tl:
                return {"hits": 0, "total": 0}
            r = term_acc([gold], [hyp], tl)
            return {"hits": r.hits, "total": r.total}

        records.append({
            "source_text_id": sid, "n_terms": len(terms),
            "n_grounded": len(grounded), "n_ungrounded": len(ungrounded),
            "baseline": sc(base, grounded), "prompt": sc(prom, grounded),
            "logit": sc(logi, grounded),
        })
        args.checkpoint.write_text(json.dumps(records))
        if i % 10 == 0:
            el = time.time() - t0
            print(f"  {i}/{len(rows)}  {el/60:.1f} min", flush=True)

    # ------------------------------------------------------------------ agg
    def per_sess(arm):
        return {r["source_text_id"]: (r[arm]["hits"], r[arm]["total"]) for r in records}
    def total(arm):
        h = sum(r[arm]["hits"] for r in records); n = sum(r[arm]["total"] for r in records)
        return (h / n if n else 0.0), h, n

    b, bh, bn = total("baseline")
    out = {"model": args.model, "glossary": args.glossary,
           "n_sessions": len(records),
           "baseline_accuracy_on_candidates": b,
           "baseline_hits": bh, "baseline_total": bn, "arms": {}}
    print(f"\n{'arm':<12} {'acc':>8} {'delta':>9} {'95% CI':>19} {'p':>8}")
    print("-" * 60)
    print(f"{'baseline':<12} {b:8.4f}")
    for arm in ("prompt", "logit"):
        a, ah, an = total(arm)
        d, p, (lo, hi) = paired_bootstrap(per_sess("baseline"), per_sess(arm))
        print(f"{arm:<12} {a:8.4f} {d:+9.4f}  [{lo:+.4f},{hi:+.4f}] {p:8.4f}")
        out["arms"][arm] = {"accuracy": a, "delta": d, "p": p, "ci": [lo, hi]}

    print(f"\nHEADROOM CHECK -- large-v3 baseline on these candidates was 0.9570")
    if bn == 0:
        print("  NO SCOREABLE TERM OCCURRENCES -- check glossary/gold alignment")
        out["headroom_exists"] = None
    else:
        print(f"  {tag} baseline: {b:.4f}  ({bh}/{bn} occurrences)  =>  "
              f"{'REAL HEADROOM EXISTS, rerun the pipeline here' if b < 0.92 else 'the already-correct wall holds on this model too'}")
        out["headroom_exists"] = bool(b < 0.92)
    out["large_v3_reference"] = 0.9570

    f = RESULTS_DIR / f"asr_side_{tag}_{args.glossary}_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {f.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
