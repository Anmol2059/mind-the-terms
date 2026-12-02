"""exp67 -- SUGD sensitivity to the number of samples N and temperature T
(ICASSP 2027 reviews 6476 Q5, 652D "N and T not ablated").

Grid: T in {0.4, 0.7, 1.0} x N in {1, 3, 5, 10}; the paper uses N=5, T=0.7.
Per session and chunk, the greedy pass (entropy) is decoded once, and for each
T ten sampled decodes are drawn once; N uses the first N of them, so the grid
costs three times ten samples instead of twelve separate runs.

Everything else is the deployable Table 3 path on whisper-large-v3: the
baseline faster-whisper transcript, LLM proposer on that transcript + agenda
title (shared by every config), RRF(SUGD, LLM), six highest candidates present
in the transcript, English targets from the term cache, NLLB biased at w=2.
Reported per config: overlap of the six terms with the paper's (N=5, T=0.7),
targeted TermAcc gain, independent list and COMET-Kiwi change vs unbiased NLLB.

    HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub CUDA_VISIBLE_DEVICES=0 \
        venv/bin/python experiments/exp67_sugd_sensitivity/run.py --n 50
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import random
import re
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import methods.discovery.sugd.sugd as sugd  # noqa: E402
from methods.cascade.nllb_mt import translate  # noqa: E402
from methods.injection.nllb_logit_biasing import translate_with_bias  # noqa: E402
from methods.discovery.llm_proposal.llm_proposal import propose_terms  # noqa: E402
from methods.discovery.fusion import reciprocal_rank_fusion  # noqa: E402
from methods.graph.term_graph import _tokens  # noqa: E402

OUT = REPO / "experiments/exp67_sugd_sensitivity/results"
MANIFEST = REPO / "data/eval_subset/es_en_pairs.jsonl"
TS, NS, NMAX = (0.4, 0.7, 1.0), (1, 3, 5, 10), 10
DEFAULT = "N5_T0.7"
DEVICE, WEIGHT, BUDGET, SEED = "cuda:0", 2.0, 6, 20261203

sugd._load_model = functools.lru_cache(maxsize=1)(sugd._load_model)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E34 = _load("exp34_run", REPO / "experiments/exp34_headline_quality_oracle/run.py")
E32 = _load("exp32_run", REPO / "experiments/exp32_mt_sweep/run.py")


def sugd_grid(audio_path: str) -> dict[str, list[str]]:
    """Top-20 SUGD words for every (N, T), same scoring as sugd.discover."""
    processor, model = sugd._load_model(device=DEVICE)
    audio = sugd._load_audio(audio_path)
    L = sugd.CHUNK_SEC * 16000
    chunks = [audio[i:i + L] for i in range(0, len(audio), L) if len(audio[i:i + L])] or [audio]
    words, ents, samples = [], [], {t: [] for t in TS}  # samples[t][chunk] = list of NMAX texts
    for ch in chunks:
        we = sugd._decode_greedy_with_entropy(ch, processor, model, DEVICE, language="es")
        words.append([w for w, _ in we])
        ents.append([e for _, e in we])
        for t in TS:
            samples[t].append([sugd._decode_sampled_text(ch, processor, model, DEVICE, t, language="es")
                               for _ in range(NMAX)])
    flat_w = [w for c in words for w in c]
    norm_e = sugd._min_max_normalize([e for c in ents for e in c])
    out = {}
    for t in TS:
        for n in NS:
            dis = [d for c, s in zip(words, samples[t]) for d in sugd._disagreement_rates(c, s[:n])]
            norm_d = sugd._min_max_normalize(dis)
            cands = []
            for w, ne, nd in zip(flat_w, norm_e, norm_d):
                clean = re.sub(r"[^\wáéíóúñÁÉÍÓÚÑüÜ]", "", w).lower()
                if len(clean) < 3 or clean in sugd._STOPWORDS:
                    continue
                cands.append((0.5 * ne + 0.5 * nd, clean))
            cands.sort(key=lambda x: x[0], reverse=True)
            out[f"N{n}_T{t}"] = [w for _, w in cands[:20]]
    return out


def six_terms(cands: list[str], asr: str, cache: dict) -> list[tuple[str, str]]:
    src, out = set(_tokens(asr)), []
    for t in cands:
        toks = _tokens(t)
        if not toks or not all(x in src for x in toks):
            continue
        if t not in cache:
            cache[t] = translate(t, device=DEVICE).strip().rstrip(".")
        e = cache[t]
        if e and e not in [x for _, x in out]:
            out.append((t, e))
        if len(out) >= BUDGET:
            break
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = [json.loads(l) for l in MANIFEST.open()]
    random.Random(SEED).shuffle(pairs)
    pairs = pairs[:args.n]
    asr_ck = E32.load_asr_checkpoint("whisper-large-v3", "fused_sugd_llm")
    base_mt = {r["source_text_id"]: r["asr0_mt0"]["mt"] for r in json.loads(E34.CKPTS["whisper-large-v3"].read_text())}
    cache = json.loads(E34.TERM_CACHE.read_text())
    ck = OUT / ".checkpoint.json"
    recs = json.loads(ck.read_text()) if ck.exists() else {}

    if not args.score_only:
        for i, p in enumerate(pairs, 1):
            sid = p["source_text_id"]
            if sid in recs or sid not in asr_ck or sid not in base_mt:
                continue
            asr = asr_ck[sid]["baseline"]["asr"]
            llm = list(propose_terms(asr, topic=p.get("specific_topic", ""), device=DEVICE))
            grid = sugd_grid(p["source_media_file"])
            rec, done = {"llm": llm, "configs": {}}, {}
            for cfg, words in grid.items():
                fused = [t for t, _ in reciprocal_rank_fusion({"sugd": words, "llm": llm})[:30]]
                terms = six_terms(fused, asr, cache)
                key = json.dumps([e for _, e in terms])
                if key not in done:
                    done[key] = translate_with_bias(asr, [e for _, e in terms], uniform_weight=WEIGHT,
                                                    device=DEVICE) if terms else base_mt[sid]
                rec["configs"][cfg] = {"sugd": words, "terms": terms, "mt_bias": done[key]}
            recs[sid] = rec
            ck.write_text(json.dumps(recs, ensure_ascii=False))
            print(f"[{i}/{len(pairs)}] {sid} distinct term sets={len(done)}", flush=True)

    sessions = E34.E28.load_baseline()
    _, oracle = E34.term_lists(sessions)
    sids = sorted(recs)
    sess = {s: sessions[s] for s in sids}
    res = {"n_sessions": len(sids), "configs": {}}
    for cfg in recs[sids[0]]["configs"]:
        ref = {s: {es for es, _ in recs[s]["configs"][DEFAULT]["terms"]} for s in sids}
        got = {s: {es for es, _ in recs[s]["configs"][cfg]["terms"]} for s in sids}
        kept = [len(ref[s] & got[s]) / len(ref[s]) for s in sids if ref[s]]
        targeted = {s: [e for _, e in recs[s]["configs"][cfg]["terms"]] for s in sids}
        conds = {"nllb": {s: base_mt[s] for s in sids}, "nllb+bias": {s: recs[s]["configs"][cfg]["mt_bias"] for s in sids}}
        sc = E34.score_conditions(sess, conds, "nllb", targeted, oracle)
        b = sc["conditions"]["nllb+bias"]
        res["configs"][cfg] = {"terms_kept_vs_default": sum(kept) / max(len(kept), 1), **{
            k: b[k] for k in ("glossary_delta", "glossary_p", "oracle_delta", "oracle_p", "kiwi_delta", "kiwi_p")}}
        r = res["configs"][cfg]
        print(f"{cfg:9s} kept {r['terms_kept_vs_default']:.2f}  dTA {r['glossary_delta']:+.3f} (p={r['glossary_p']:.3f})"
              f"  dIndep {r['oracle_delta']:+.3f}  dKiwi {r['kiwi_delta']:+.4f} (p={r['kiwi_p']:.3f})", flush=True)
    f = OUT / f"sensitivity_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps({"generated": datetime.now().isoformat(timespec="seconds"), **res}, indent=1))
    print("wrote", f.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
