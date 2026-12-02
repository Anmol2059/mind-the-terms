"""exp68 -- causal use: discover from the first half, bias only the second half
(ICASSP 2027 reviews 652D "needs the entire speech", 9665 W2).

For each EPIC session (whisper-large-v3, NLLB, w=2):
  * the first half of the audio (by time) is transcribed and fed to SUGD and
    the LLM proposer; nothing from the second half is used for discovery
  * six highest-fused candidates present in that prefix transcript are kept
  * the session's full baseline transcript is split by sentence at half its
    length; first-half sentences keep the unbiased translation, second-half
    sentences are translated with the six prefix terms biased (w=2)
Compared with the unbiased cascade on the whole session, so the targeted gain
can come only from the second half (a lower bound on a streaming system that
keeps discovering as it goes). Also reported: the share of the prefix terms that
recur in the second half of the gold transcript.

    HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub CUDA_VISIBLE_DEVICES=0 \
        venv/bin/python experiments/exp68_causal_prefix/run.py
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import methods.discovery.sugd.sugd as sugd  # noqa: E402
import methods.cascade.nllb_mt as nllb_mt  # noqa: E402
from methods.cascade.whisper_asr import transcribe  # noqa: E402
from methods.injection.nllb_logit_biasing import translate_with_bias  # noqa: E402
from methods.discovery.llm_proposal.llm_proposal import propose_terms  # noqa: E402
from methods.discovery.fusion import reciprocal_rank_fusion  # noqa: E402
from methods.graph.term_graph import _tokens  # noqa: E402

OUT = REPO / "experiments/exp68_causal_prefix/results"
AUDIO = REPO / "data/prefix_epic"
MANIFEST = REPO / "data/eval_subset/es_en_pairs.jsonl"
DEVICE, WEIGHT, BUDGET = "cuda:0", 2.0, 6

sugd._load_model = functools.lru_cache(maxsize=1)(sugd._load_model)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E34 = _load("exp34_run", REPO / "experiments/exp34_headline_quality_oracle/run.py")
E32 = _load("exp32_run", REPO / "experiments/exp32_mt_sweep/run.py")


def prefix_wav(p: dict) -> str:
    import librosa
    import soundfile as sf
    f = AUDIO / f"{p['source_text_id']}.wav"
    if not f.exists():
        AUDIO.mkdir(parents=True, exist_ok=True)
        y, _ = librosa.load(p["source_media_file"], sr=16000, mono=True)
        sf.write(f, y[: len(y) // 2], 16000)
    return str(f)


def split_half(text: str) -> tuple[list[str], list[str]]:
    sents = [s.strip() for s in nllb_mt._SENTENCE_SPLIT.split(text.strip()) if s.strip()]
    acc, cut = 0, len(sents)
    total = sum(len(s) for s in sents)
    for i, s in enumerate(sents):
        if acc >= total / 2:
            cut = i
            break
        acc += len(s)
    return sents[:cut], sents[cut:]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = [json.loads(l) for l in MANIFEST.open()]
    pairs = pairs[:args.limit] if args.limit else pairs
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
            audio = prefix_wav(p)
            pre_asr = transcribe(audio, device=DEVICE)
            words = [c.word for c in sugd.discover(audio, device=DEVICE, top_n=20)]
            llm = list(propose_terms(pre_asr, topic=p.get("specific_topic", ""), device=DEVICE))
            fused = [t for t, _ in reciprocal_rank_fusion({"sugd": words, "llm": llm})[:30]]
            src, terms = set(_tokens(pre_asr)), []
            for t in fused:
                toks = _tokens(t)
                if toks and all(x in src for x in toks):
                    if t not in cache:
                        cache[t] = nllb_mt.translate(t, device=DEVICE).strip().rstrip(".")
                    e = cache[t]
                    if e and e not in [x for _, x in terms]:
                        terms.append((t, e))
                if len(terms) >= BUDGET:
                    break
            first, second = split_half(asr_ck[sid]["baseline"]["asr"])
            first_mt = nllb_mt.translate(" ".join(first), device=DEVICE) if first else ""
            second_mt = (translate_with_bias(" ".join(second), [e for _, e in terms], uniform_weight=WEIGHT,
                                             device=DEVICE) if terms else nllb_mt.translate(" ".join(second), device=DEVICE)) if second else ""
            recs[sid] = {"prefix_asr": pre_asr, "terms": terms, "n_first": len(first), "n_second": len(second),
                         "mt_causal": (first_mt + " " + second_mt).strip(), "second_text": " ".join(second)}
            ck.write_text(json.dumps(recs, ensure_ascii=False))
            print(f"[{i}/{len(pairs)}] {sid} terms={[t for t, _ in terms]}", flush=True)

    sessions = E34.E28.load_baseline()
    _, oracle = E34.term_lists(sessions)
    sids = sorted(recs)
    sess = {s: sessions[s] for s in sids}
    targeted = {s: [e for _, e in recs[s]["terms"]] for s in sids}
    # how often do prefix terms recur in the second half of the session's transcript?
    rec_n = rec_d = 0
    for s in sids:
        second = set(_tokens(recs[s]["second_text"]))
        for es, _ in recs[s]["terms"]:
            rec_d += 1
            rec_n += all(x in second for x in _tokens(es))
    conds = {"nllb": {s: base_mt[s] for s in sids}, "nllb+causal": {s: recs[s]["mt_causal"] for s in sids}}
    res = E34.score_conditions(sess, conds, "nllb", targeted, oracle)
    E34.print_table("causal: prefix discovery, second-half bias (large-v3, w=2)", res, "nllb")
    print(f"prefix terms recurring in the second half: {rec_n}/{rec_d} = {rec_n / max(rec_d, 1):.3f}")
    f = OUT / f"causal_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps({"generated": datetime.now().isoformat(timespec="seconds"),
                             "prefix_term_recurrence": rec_n / max(rec_d, 1), **res}, indent=1))
    print("wrote", f.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
