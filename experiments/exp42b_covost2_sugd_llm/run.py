"""exp42b -- CoVoST 2 transfer check with the paper's own discovery (SUGD + LLM).

exp42's 4-shard run (results_half8shards, 6,612 utterances) fused SUGD +
TF-IDF + LLM, the combination Table 2 finds weakest on EPIC. This re-runs
discovery with SUGD + LLM only -- the same RRF call as Table 2's
fused_sugd_llm (exp02/make_ablation_fusions.py) -- and keeps everything else
identical to exp42: same utterances, cached Whisper large-v3 transcripts and
baseline NLLB translations, same grounding, budget 2, w=2, same scoring.
sugd.discover is called with its defaults (aggregate="occurrence"), as in exp42.

Sharded across GPUs, then scored once:
    HF_HUB_CACHE=... CUDA_VISIBLE_DEVICES=0 venv/bin/python run.py --shard 0 --num-shards 2
    HF_HUB_CACHE=... CUDA_VISIBLE_DEVICES=1 venv/bin/python run.py --shard 1 --num-shards 2
    HF_HUB_CACHE=... CUDA_VISIBLE_DEVICES=0 venv/bin/python run.py --score
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from methods.discovery.sugd import sugd  # noqa: E402
from methods.discovery.llm_proposal.llm_proposal import propose_terms  # noqa: E402
from methods.discovery.fusion import reciprocal_rank_fusion  # noqa: E402
from methods.cascade.nllb_mt import translate  # noqa: E402
from methods.injection.nllb_logit_biasing import translate_with_bias  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E42 = _load("exp42_run", REPO / "experiments/exp42_covost2_generalization/run.py")

DATA_DIR = REPO / "data/covost2_half8shards"
PREV = REPO / "experiments/exp42_covost2_generalization/results_half8shards"
RESULTS = REPO / "experiments/exp42b_covost2_sugd_llm/results"
DEVICE, BUDGET, WEIGHT, FUSION_TOP_N = "cuda:0", 2, 2.0, 20


def manifest() -> list[dict]:
    return [json.loads(l) for l in (DATA_DIR / "manifest.jsonl").open()]


def load_cache() -> dict:
    cache = json.loads((PREV / ".term_cache.json").read_text())
    for f in RESULTS.glob(".term_cache_*.json"):
        cache.update(json.loads(f.read_text()))
    return cache


def make_to_en(cache: dict, own_file: Path):
    own = json.loads(own_file.read_text()) if own_file.exists() else {}

    def to_en(term: str) -> str:
        if term not in cache:
            cache[term] = own[term] = translate(term, device=DEVICE).strip().rstrip(".").lower()
            own_file.write_text(json.dumps(own, ensure_ascii=False))
        return cache[term]
    return to_en


def run_shard(k: int, n: int) -> int:
    man = manifest()
    baseline = json.loads((PREV / ".checkpoint_baseline.json").read_text())
    mine = [m for i, m in enumerate(man) if i % n == k]
    to_en = make_to_en(load_cache(), RESULTS / f".term_cache_shard{k}.json")
    ck = RESULTS / f".checkpoint_shard{k}.json"
    recs = json.loads(ck.read_text()) if ck.exists() else {}
    print(f"shard {k}/{n}: {len(mine)} utterances, {len(recs)} already done", flush=True)
    t0, done0 = time.time(), len(recs)
    for i, m in enumerate(mine, 1):
        sid = m["id"]
        if sid in recs:
            continue
        asr_es = baseline[sid]["asr"]
        cands = sugd.discover(m["audio_path"], device=DEVICE, top_n=FUSION_TOP_N, language="es")
        words = [c.word if hasattr(c, "word") else c["word"] for c in cands]
        llm = list(propose_terms(asr_es, topic="", device=DEVICE))
        fused = sorted(reciprocal_rank_fusion({"sugd": words, "llm": llm}), key=lambda x: -x[1])[:FUSION_TOP_N]

        src_toks = set(E42.norm(t) for t in asr_es.split())
        grounded = []
        for term, _ in fused:
            if len(grounded) >= BUDGET:
                break
            if not all(E42.norm(w) in src_toks for w in str(term).split()):
                continue
            en = to_en(term)
            if en and en not in grounded:
                grounded.append(en)
        mt_b = (translate_with_bias(asr_es, grounded, uniform_weight=WEIGHT, device=DEVICE)
                if grounded else baseline[sid]["mt"])
        recs[sid] = {"fused_candidates": [t for t, _ in fused], "grounded_en": grounded, "mt_biased": mt_b}
        if i % 10 == 0 or i == len(mine):
            ck.write_text(json.dumps(recs, ensure_ascii=False))
        if i % 100 == 0:
            el, new = time.time() - t0, len(recs) - done0
            print(f"shard {k}: {len(recs)}/{len(mine)}  {el / 60:.1f} min, "
                  f"~{el / max(new, 1) * (len(mine) - len(recs)) / 60:.0f} min left", flush=True)
    ck.write_text(json.dumps(recs, ensure_ascii=False))
    print(f"shard {k}: done", flush=True)
    return 0


def score() -> int:
    from scripts.common.metrics import term_acc
    from methods.eval.significance import paired_bootstrap_mean
    from methods.eval.bleu_chrf import corpus_bleu, corpus_chrf
    from methods.eval.comet_kiwi import corpus_comet_kiwi
    from methods.eval.comet_da import corpus_comet_da

    man = manifest()
    baseline = json.loads((PREV / ".checkpoint_baseline.json").read_text())
    recs = {}
    for f in RESULTS.glob(".checkpoint_shard*.json"):
        recs.update(json.loads(f.read_text()))
    missing = [m["id"] for m in man if m["id"] not in recs]
    if missing:
        print(f"{len(missing)} utterances not decoded yet")
        return 1
    to_en = make_to_en(load_cache(), RESULTS / ".term_cache_score.json")
    oracle_en = {sid: [to_en(t) for t in ts] for sid, ts in E42.build_oracle(man).items()}

    ref = [m["translation_en"] for m in man]
    src = [m["sentence_es"] for m in man]
    hyp_b = [baseline[m["id"]]["mt"] for m in man]
    hyp_a = [recs[m["id"]]["mt_biased"] for m in man]

    def per_utt(hyps, lists):
        out = {}
        for m, hyp in zip(man, hyps):
            ts = lists.get(m["id"], [])
            out[m["id"]] = (0, 0) if not ts else (lambda r: (r.hits, r.total))(term_acc([m["translation_en"]], [hyp], ts))
        return out

    def acc(d, ks):
        h, n = sum(d[k][0] for k in ks), sum(d[k][1] for k in ks)
        return h / n if n else 0.0

    def boot(pb_, pa):  # same paired bootstrap over utterances as exp42
        rng = random.Random(42)
        keys = [k for k in pa if pa[k][1] > 0 or pb_[k][1] > 0]
        obs = acc(pa, keys) - acc(pb_, keys)
        ds = sorted(acc(pa, s) - acc(pb_, s) for s in ([keys[rng.randrange(len(keys))] for _ in keys] for _ in range(10000)))
        p = 2 * sum(1 for d in ds if (d <= 0 if obs >= 0 else d >= 0)) / 10000
        return obs, min(p, 1.0)

    targeted = {m["id"]: recs[m["id"]]["grounded_en"] for m in man}
    rep = {"generated": datetime.now().isoformat(timespec="seconds"), "n": len(man), "budget": BUDGET,
           "weight": WEIGHT, "discovery": "SUGD + LLM (RRF, as Table 2)"}
    for name, lists in [("targeted_termacc", targeted), ("independent_oracle_termacc", oracle_en)]:
        b, a = per_utt(hyp_b, lists), per_utt(hyp_a, lists)
        keys = list(b)
        d, p = boot(b, a)
        rep[name] = {"before": acc(b, keys), "after": acc(a, keys), "total": sum(v[1] for v in b.values()),
                     "delta": d, "p": p}
    for name, fn in [("comet_kiwi", lambda h: corpus_comet_kiwi(src, h, normalize=False, gpus=1, device=DEVICE)),
                     ("comet_da", lambda h: corpus_comet_da(src, ref, h, normalize=False, gpus=1))]:
        sb, sa = fn(hyp_b)["segment_scores"], fn(hyp_a)["segment_scores"]
        s = paired_bootstrap_mean(sa, sb)
        rep[name] = {"before": sum(sb) / len(sb), "after": sum(sa) / len(sa), "delta": s["delta"], "p": s["p_value"]}
    rep["bleu"] = {"before": corpus_bleu(ref, hyp_b, normalize=False), "after": corpus_bleu(ref, hyp_a, normalize=False)}
    rep["chrf"] = {"before": corpus_chrf(ref, hyp_b, normalize=False), "after": corpus_chrf(ref, hyp_a, normalize=False)}
    print(json.dumps(rep, indent=1))
    f = RESULTS / f"covost2_sugd_llm_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(rep, indent=1))
    print(f"wrote {f.relative_to(REPO)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--score", action="store_true")
    a, _ = ap.parse_known_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    return score() if a.score else run_shard(a.shard, a.num_shards)


if __name__ == "__main__":
    raise SystemExit(main())
