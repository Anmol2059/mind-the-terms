"""exp65 -- does the pipeline survive added noise? (ICASSP 2027 review 652D)

Reviewer: "Entropy during ASR decoding will depend on audio noise level -- so if
I add noise to the audio, I will get different domain terms?"

Same sessions, four conditions: clean, a second clean run (SUGD samples at
T=0.7, so this is the run-to-run floor for term overlap), and white Gaussian
noise at SNR 10 dB and at 0 dB (seeded). Every condition runs the full deployable path of Table 3
from its own audio, so the only difference between conditions is the noise:
  ASR      faster-whisper large-v3, beam 5 (as the baseline cascade)
  SUGD     on the (noisy) audio, top 20
  LLM      Qwen2.5-1.5B on the condition's own ASR transcript + agenda title
  fusion   RRF(SUGD, LLM), six highest-fused candidates present in the
           condition's own ASR transcript, English target from the cached
           isolated NLLB translation (NLLB isolated translation if missing)
  MT       NLLB unbiased and NLLB biased at w=2 on the condition's transcript
Clean is recomputed the same way (the LLM sees the ASR transcript, not the gold
one), so clean vs noisy compares like with like.

Reported per condition: WER vs the gold Spanish transcript, overlap of the six
selected terms with clean (share of clean's terms kept, Jaccard), and the bias
effect within the condition (targeted TermAcc on its own six terms, independent
list TermAcc, COMET-Kiwi vs gold source, paired session bootstrap).

    HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub CUDA_VISIBLE_DEVICES=1 \
        venv/bin/python experiments/exp65_noise_robustness/run.py --n 30
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import random
import re
import sys
import zlib
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

import methods.discovery.sugd.sugd as sugd  # noqa: E402
from methods.cascade.whisper_asr import transcribe  # noqa: E402
from methods.cascade.nllb_mt import translate  # noqa: E402
from methods.injection.nllb_logit_biasing import translate_with_bias  # noqa: E402
from methods.discovery.llm_proposal.llm_proposal import propose_terms  # noqa: E402
from methods.discovery.fusion import reciprocal_rank_fusion  # noqa: E402
from methods.graph.term_graph import _tokens  # noqa: E402

OUT = REPO / "experiments/exp65_noise_robustness/results"
AUDIO_DIR = REPO / "data/noisy_epic"
MANIFEST = REPO / "data/eval_subset/es_en_pairs.jsonl"
CONDS = {"clean": None, "clean_rerun": None, "snr10": 10.0, "snr0": 0.0}
DEVICE, WEIGHT, BUDGET, SEED = "cuda:0", 2.0, 6, 20261202

sugd._load_model = functools.lru_cache(maxsize=1)(sugd._load_model)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E34 = _load("exp34_run", REPO / "experiments/exp34_headline_quality_oracle/run.py")


def noisy_wav(p: dict, cond: str) -> str:
    snr = CONDS[cond]
    if snr is None:
        return p["source_media_file"]
    import librosa
    import soundfile as sf
    f = AUDIO_DIR / cond / f"{p['source_text_id']}.wav"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        y, _ = librosa.load(p["source_media_file"], sr=16000, mono=True)
        rng = np.random.default_rng(SEED + zlib.crc32(p["source_text_id"].encode()))
        noise = rng.standard_normal(len(y)).astype(np.float32)
        scale = np.sqrt(np.mean(y ** 2) / (np.mean(noise ** 2) * 10 ** (snr / 10)))
        x = y + scale * noise
        x = x / max(1.0, float(np.max(np.abs(x))))
        sf.write(f, x, 16000)
    return str(f)


def six_terms(cands: list[str], asr: str, cache: dict) -> list[tuple[str, str]]:
    """(Spanish, English) for the six highest candidates present in the ASR text."""
    src = set(_tokens(asr))
    out = []
    for t in cands:
        toks = _tokens(t)
        if not toks or not all(x in src for x in toks):
            continue
        en = cache.get(t)
        if not en:
            en = translate(t, device=DEVICE).strip().rstrip(".")
            cache[t] = en
        if en and en not in [e for _, e in out]:
            out.append((t, en))
        if len(out) >= BUDGET:
            break
    return out


def run_session(p: dict, cond: str, cache: dict) -> dict:
    audio = noisy_wav(p, cond)
    asr = transcribe(audio, device=DEVICE)
    sugd_words = [c.word for c in sugd.discover(audio, device=DEVICE, top_n=20)]
    llm = propose_terms(asr, topic=p.get("specific_topic", ""), device=DEVICE)
    fused = [t for t, _ in reciprocal_rank_fusion({"sugd": sugd_words, "llm": list(llm)})[:30]]
    terms = six_terms(fused, asr, cache)
    mt = translate(asr, device=DEVICE)
    mt_bias = translate_with_bias(asr, [e for _, e in terms], uniform_weight=WEIGHT,
                                  device=DEVICE) if terms else mt
    return {"asr": asr, "sugd": sugd_words, "llm": list(llm), "terms": terms, "mt": mt, "mt_bias": mt_bias}


def summarize(recs: dict, sessions: dict, oracle: dict) -> dict:
    import jiwer
    sids = sorted(s for s in recs["clean"] if all(s in recs[c] for c in CONDS))
    out = {"n_sessions": len(sids), "conditions": {}}
    clean_terms = {s: {es for es, _ in recs["clean"][s]["terms"]} for s in sids}
    for c in CONDS:
        r = {s: recs[c][s] for s in sids}
        norm = lambda t: " ".join(re.sub(r"[^\w\s]", " ", t.lower()).split())
        wer = jiwer.wer([norm(sessions[s]["source"]) for s in sids], [norm(r[s]["asr"]) for s in sids])
        kept, jac = [], []
        for s in sids:
            a, b = clean_terms[s], {es for es, _ in r[s]["terms"]}
            if a:
                kept.append(len(a & b) / len(a))
            if a | b:
                jac.append(len(a & b) / len(a | b))
        targeted = {s: [en for _, en in r[s]["terms"]] for s in sids}
        conds = {"nllb": {s: r[s]["mt"] for s in sids}, "nllb+bias": {s: r[s]["mt_bias"] for s in sids}}
        scored = E34.score_conditions({s: sessions[s] for s in sids}, conds, "nllb", targeted, oracle)
        out["conditions"][c] = {"wer": wer, "terms_kept_from_clean": float(np.mean(kept)),
                                "jaccard_with_clean": float(np.mean(jac)), "bias": scored}
        print(f"\n== {c}: WER {wer:.3f}  kept {np.mean(kept):.2f}  Jaccard {np.mean(jac):.2f}")
        E34.print_table(c, scored, "nllb")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    pairs = [json.loads(l) for l in MANIFEST.open()]
    random.Random(SEED).shuffle(pairs)
    pairs = pairs[:args.n]
    cache_f = E34.TERM_CACHE
    cache = json.loads(cache_f.read_text())
    ck = OUT / ".checkpoint.json"
    recs = json.loads(ck.read_text()) if ck.exists() else {}
    for c in CONDS:
        recs.setdefault(c, {})

    if not args.score_only:
        for i, p in enumerate(pairs, 1):
            sid = p["source_text_id"]
            for c in CONDS:
                if sid in recs[c]:
                    continue
                recs[c][sid] = run_session(p, c, cache)
                ck.write_text(json.dumps(recs, ensure_ascii=False))
                print(f"[{i}/{len(pairs)}] {c} {sid} terms={[es for es, _ in recs[c][sid]['terms']]}", flush=True)

    sessions = E34.E28.load_baseline()
    _, oracle = E34.term_lists(sessions)
    res = summarize(recs, sessions, oracle)
    f = OUT / f"noise_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps({"generated": datetime.now().isoformat(timespec="seconds"), "snr_db": CONDS,
                             "noise": "white Gaussian", **res}, indent=1))
    print("wrote", f.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
