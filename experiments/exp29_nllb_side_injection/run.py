"""exp29 -- does biasing NLLB's decoder recover the gain that leaks between
Whisper's output and end-to-end TermAcc?

Background
----------
Overnight (2026-08-31->09-01): whisper-small/base Whisper-side logit biasing
gives a real, significant ASR-side gain (base +0.044 p=0.0002, small +0.021
p=0.0092, vs the gold Spanish transcript) that shrinks to non-significant by
end-to-end grounded TermAcc (base +0.015 p=0.30, small +0.011 p=0.32,
against the interpreter reference). Ch.6 S6.4 explicitly names NLLB-side
biasing as unattempted: "boosting is applied only to the ASR stage ...
Nothing in this thesis's pipeline biases NLLB's decoding". This tests the
direct hypothesis that the gap is that missing dual-sided step -- exactly
the design InterpretBench (Ch.8) already proposes for the live system, never
evaluated in the offline setting.

Design: a 2x2, reusing cached decodes
--------------------------------------
Four conditions, ASR side x MT side, each independently on or off:

    ASR: none | Whisper logit bias (tonight's winning arm)
    MT:  none | NLLB logit bias (this experiment, new)

ASR outputs are NOT re-decoded: both ASR arms are read directly from last
night's exp04 checkpoint (`.checkpoint_inject_<model>_<glossary>.json`,
fields `baseline`/`logit`, each already carrying its own `asr` text). Only
the MT stage runs here, so this is GPU-light: one NLLB decode pass per
(session, ASR-arm, MT-arm) combination, no Whisper involved at all.

Terms biased on the MT side are each condition's own grounded glossary,
already translated (`data/cache/term_translations_es_en.json`) -- the exact
same term-selection logic as the ASR side, just applied to English tokens
in NLLB's vocabulary instead of Spanish tokens in Whisper's.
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

from methods.cascade.nllb_mt import translate as translate_plain  # noqa: E402
from methods.injection.nllb_logit_biasing import translate_with_bias  # noqa: E402
from methods.eval.normalization import normalize_epic_transcript  # noqa: E402
from scripts.common.metrics import term_acc  # noqa: E402

RESULTS_DIR = REPO_ROOT / "experiments/exp29_nllb_side_injection/results"
INJECT_DIR = REPO_ROOT / "experiments/exp04_injection_ablation/results"
BASE01 = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
TERM_CACHE = REPO_ROOT / "data/cache/term_translations_es_en.json"
GLOSSARY_ROOT = REPO_ROOT / "data/glossaries/discovered"

MT_WEIGHT = 4.0
N_BOOT = 10000
SEED = 42


def load_refs():
    out = {}
    for line in BASE01.open():
        if line.strip():
            d = json.loads(line)
            out[d["source_text_id"]] = d["reference_normalized"]
    return out


def load_asr_checkpoint(model_tag: str, glossary: str):
    f = INJECT_DIR / f".checkpoint_inject_{model_tag}_{glossary}.json"
    if not f.exists():
        f = INJECT_DIR / f".checkpoint_inject_{model_tag}_fused_sugd_llm.json"
    return {r["source_text_id"]: r for r in json.loads(f.read_text())}


def en_terms_for(sid: str, glossary: str, cache: dict, k: int = 6) -> list[str]:
    """Same top-k grounded->English terms the ASR side already used tonight."""
    f = GLOSSARY_ROOT / glossary / f"{sid}.json"
    if not f.exists():
        return []
    key = "word" if glossary == "sugd" else "term"
    out = []
    for c in json.loads(f.read_text()).get("candidates", []):
        t = c.get(key) or c.get("term") or c.get("word")
        if t and t in cache:
            en = cache[t]
            if en not in out:
                out.append(en)
        if len(out) >= k:
            break
    return out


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
    ap.add_argument("--model-tag", required=True, help="whisper-small or whisper-base")
    ap.add_argument("--glossary", default="fused_sugd_llm")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.checkpoint is None:
        args.checkpoint = RESULTS_DIR / f".checkpoint_{args.model_tag}_{args.glossary}.json"

    refs = load_refs()
    asr_ckpt = load_asr_checkpoint(args.model_tag, args.glossary)
    cache = json.loads(TERM_CACHE.read_text())
    sids = sorted(set(refs) & set(asr_ckpt))
    if args.limit:
        sids = sids[: args.limit]

    records, done = [], set()
    if args.checkpoint.exists():
        records = json.loads(args.checkpoint.read_text())
        done = {r["source_text_id"] for r in records}
        print(f"resuming: {len(done)} done", flush=True)

    print(f"exp29: model={args.model_tag} glossary={args.glossary} {len(sids)} sessions, "
          f"MT-only decode (ASR reused from tonight)", flush=True)
    t0 = time.time()
    for i, sid in enumerate(sids, 1):
        if sid in done:
            continue
        rec_asr = asr_ckpt[sid]
        en_terms = en_terms_for(sid, args.glossary, cache)
        refn = normalize_epic_transcript(refs[sid])

        try:
            row = {"source_text_id": sid, "n_en_terms": len(en_terms)}
            for asr_flag, asr_arm in ((0, "baseline"), (1, "logit")):
                asr_text = rec_asr[asr_arm]["asr"]
                for mt_flag in (0, 1):
                    key = f"asr{asr_flag}_mt{mt_flag}"
                    if mt_flag == 0:
                        mt_out = translate_plain(asr_text, device=args.device)
                    else:
                        mt_out = translate_with_bias(asr_text, en_terms,
                                                     uniform_weight=MT_WEIGHT,
                                                     device=args.device) if en_terms \
                                 else translate_plain(asr_text, device=args.device)
                    r = term_acc([refn], [normalize_epic_transcript(mt_out)], en_terms) \
                        if en_terms else None
                    row[key] = {"mt": mt_out, "hits": r.hits if r else 0,
                               "total": r.total if r else 0}
        except Exception as e:
            print(f"  ! {sid}: {e}", flush=True)
            continue

        records.append(row)
        args.checkpoint.write_text(json.dumps(records))
        if i % 10 == 0:
            print(f"  {i}/{len(sids)}  {(time.time()-t0)/60:.1f} min", flush=True)

    def per(k):
        return {r["source_text_id"]: (r[k]["hits"], r[k]["total"]) for r in records}
    def tot(k):
        h = sum(r[k]["hits"] for r in records); n = sum(r[k]["total"] for r in records)
        return (h / n if n else 0.0), h, n

    out = {"model_tag": args.model_tag, "glossary": args.glossary, "n_sessions": len(records),
          "design": "2x2, ASR{none,logit-bias} x MT{none,logit-bias}; ASR reused from "
                    "tonight's checkpoint, only NLLB re-decoded", "combos": {}}
    print(f"\n{'condition':<14} {'TermAcc':>9} {'vs asr0_mt0':>12} {'95% CI':>19} {'p':>8}")
    print("-" * 68)
    base_per = per("asr0_mt0")
    b, bh, bn = tot("asr0_mt0")
    print(f"{'asr0_mt0 (baseline)':<14} {b:9.4f}                          ({bh}/{bn})")
    out["combos"]["asr0_mt0"] = {"term_acc": b, "hits": bh, "total": bn}
    for k in ("asr0_mt1", "asr1_mt0", "asr1_mt1"):
        v, h, n = tot(k)
        d, p, (lo, hi) = paired_bootstrap(base_per, per(k))
        star = " ***" if p < 0.05 else ""
        print(f"{k:<14} {v:9.4f}  {d:+11.4f}  [{lo:+.4f},{hi:+.4f}] {p:8.4f}{star}")
        out["combos"][k] = {"term_acc": v, "delta_vs_baseline": d, "p": p, "ci": [lo, hi]}

    # the specific comparison this experiment exists to make
    d2, p2, ci2 = paired_bootstrap(per("asr1_mt0"), per("asr1_mt1"))
    print(f"\nDUAL-SIDED GAIN (asr1_mt1 vs asr1_mt0, i.e. does MT bias add on top "
          f"of ASR bias alone): delta={d2:+.4f} p={p2:.4f} CI=[{ci2[0]:+.4f},{ci2[1]:+.4f}]")
    out["dual_sided_gain_over_asr_only"] = {"delta": d2, "p": p2, "ci": list(ci2)}

    f = RESULTS_DIR / f"nllb_side_{args.model_tag}_{args.glossary}_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {f.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
