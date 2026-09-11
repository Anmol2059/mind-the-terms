"""exp04 injection ablation on a WEAKER ASR model -- the top-priority gap.

Why this variant exists
-----------------------
Every injection result in this thesis was measured on `whisper-large-v3`,
which exp12 showed is already correct on 92-99% of the proposed terms, and
exp28 then showed produces no end-to-end gain on any fair comparison. That is
the one model structurally guaranteed to show nothing: there is almost nothing
left to recover. The method has therefore never been tested where headroom
actually exists.

This runs the full end-to-end ablation -- no injection / prompt-only /
logit-only -- on `whisper-small` (10.2% WER) and `whisper-base` (23.3% WER),
scoring the complete cascade output against the interpreter reference exactly
as exp04 does on large-v3.

Scope, stated up front
----------------------
The dynamic confidence-gated policy is NOT included here. It needs per-term
COMET-Kiwi deltas measured on THIS model (`methods/ranking/comet_kiwi_delta.py`
decodes through the large-v3 path), and transferring large-v3's ranking to a
different recogniser would be exactly the cross-model transfer error exp21
warns about. The two fixed mechanisms are what this script tests; porting the
ranking stage is a separate follow-up, noted in docs/schedules_small_base.md.

All three arms decode through the same `small_model_apply.transcribe_with_plan`
code path on the same checkpoint, so no backend difference can masquerade as
an injection effect. TermAcc is grounded-only (exp22) and paired-bootstrapped
by session (exp19).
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
from methods.graph.term_graph import _tokens  # noqa: E402
from methods.injection.small_model_apply import transcribe_with_plan  # noqa: E402
from methods.eval.normalization import normalize_epic_transcript  # noqa: E402
from scripts.common.metrics import term_acc  # noqa: E402

RESULTS_DIR = REPO_ROOT / "experiments/exp04_injection_ablation/results"
PAIRS = REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl"
BASE01 = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
GLOSSARY_ROOT = REPO_ROOT / "data/glossaries/discovered"
TERM_CACHE = REPO_ROOT / "data/cache/term_translations_es_en.json"
LOGIT_WEIGHT = 1.5
TOP_K = 6
N_BOOT = 10000
SEED = 42
ARMS = ("baseline", "prompt", "logit")

GLOSSARY_KEYS = {"fused_sugd_llm": "term", "fused": "term", "sugd": "word",
                 "ragm": "term", "fused_sugd_gemini": "term"}


def load_ref():
    """sid -> (gold Spanish source, English interpreter reference)."""
    out = {}
    for line in BASE01.open():
        if line.strip():
            d = json.loads(line)
            out[d["source_text_id"]] = (d["source_normalized"], d["reference_normalized"])
    return out


def audio_by_sid():
    out = {}
    for line in PAIRS.open():
        if line.strip():
            d = json.loads(line)
            out[d["source_text_id"]] = d.get("source_media_file")
    return out


def glossary_terms(sid, glossary, k=TOP_K):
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


def grounded(terms, gold):
    src = set(_tokens(gold))
    return [t for t in terms if (tt := _tokens(t)) and all(x in src for x in tt)]


def paired_bootstrap(pa, pb, n_boot=N_BOOT, seed=SEED):
    rng = random.Random(seed)
    keys = [k for k in pa if pa[k][1] > 0 or pb[k][1] > 0]
    if not keys:
        return 0.0, 1.0, (0.0, 0.0)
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
    return obs, min(p, 1.0), (d[int(.025 * n_boot)], d[int(.975 * n_boot)])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--glossary", default="fused_sugd_llm", choices=sorted(GLOSSARY_KEYS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = args.model.split("/")[-1]
    if args.checkpoint is None:
        args.checkpoint = RESULTS_DIR / f".checkpoint_inject_{tag}_{args.glossary}.json"

    ref = load_ref()
    audio = audio_by_sid()
    sids = [s for s in ref if s in audio]
    if args.limit:
        sids = sids[: args.limit]

    tcache = json.loads(TERM_CACHE.read_text())
    records, done = [], set()
    if args.checkpoint.exists():
        records = json.loads(args.checkpoint.read_text())
        done = {r["source_text_id"] for r in records}
        print(f"resuming: {len(done)} done", flush=True)

    print(f"exp04-small/base: model={args.model} glossary={args.glossary} "
          f"{len(sids)} sessions, arms={ARMS}", flush=True)
    t0 = time.time()
    for i, sid in enumerate(sids, 1):
        if sid in done:
            continue
        gold, reference = ref[sid]
        terms = glossary_terms(sid, args.glossary)
        g = grounded(terms, gold)
        en_terms = [tcache[t] for t in g if t in tcache]

        try:
            asr = {
                "baseline": transcribe_with_plan(audio[sid], args.model, [], [], [], device=args.device),
            }
            asr["prompt"] = transcribe_with_plan(audio[sid], args.model, terms, [], [],
                                                 device=args.device) if terms else asr["baseline"]
            asr["logit"] = transcribe_with_plan(audio[sid], args.model, [], terms,
                                                [LOGIT_WEIGHT] * len(terms),
                                                device=args.device) if terms else asr["baseline"]
            mt = {a: translate(asr[a], device=args.device) for a in ARMS}
        except Exception as e:
            print(f"  ! {sid}: {e}", flush=True)
            continue

        rec = {"source_text_id": sid, "n_terms": len(terms), "n_grounded": len(g),
               "n_en_terms": len(en_terms)}
        refn = normalize_epic_transcript(reference)
        for a in ARMS:
            r = term_acc([refn], [normalize_epic_transcript(mt[a])], en_terms) if en_terms else None
            rec[a] = {"asr": asr[a], "mt": mt[a],
                      "hits": r.hits if r else 0, "total": r.total if r else 0}
        records.append(rec)
        args.checkpoint.write_text(json.dumps(records))
        if i % 5 == 0:
            print(f"  {i}/{len(sids)}  {(time.time()-t0)/60:.1f} min", flush=True)

    # ------------------------------------------------------------------ agg
    def per(a):
        return {r["source_text_id"]: (r[a]["hits"], r[a]["total"]) for r in records}
    def tot(a):
        h = sum(r[a]["hits"] for r in records); n = sum(r[a]["total"] for r in records)
        return (h / n if n else 0.0), h, n

    out = {"model": args.model, "glossary": args.glossary, "n_sessions": len(records),
           "note": "grounded TermAcc vs interpreter reference; dynamic policy excluded "
                   "(needs per-model COMET-Kiwi-delta ranking)", "arms": {}}
    b, bh, bn = tot("baseline")
    print(f"\n{'arm':<12} {'TermAcc':>9} {'delta':>9} {'95% CI':>19} {'p':>8}")
    print("-" * 62)
    print(f"{'baseline':<12} {b:9.4f}                 ({bh}/{bn})")
    out["arms"]["baseline"] = {"term_acc": b, "hits": bh, "total": bn}
    for a in ("prompt", "logit"):
        v, h, n = tot(a)
        d, p, (lo, hi) = paired_bootstrap(per("baseline"), per(a))
        print(f"{a:<12} {v:9.4f} {d:+9.4f}  [{lo:+.4f},{hi:+.4f}] {p:8.4f}")
        out["arms"][a] = {"term_acc": v, "delta": d, "p": p, "ci": [lo, hi]}

    f = RESULTS_DIR / f"inject_{tag}_{args.glossary}_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {f.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
