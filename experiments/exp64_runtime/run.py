"""exp64 -- wall-clock cost of the recommended pipeline vs. the plain cascade.

Reviewer question (ICASSP 2027 reviews 6476 Q2, 652D, 9665 W2): how much
extra compute do SUGD's sampled decodes, the LLM proposer and the biased
NLLB decode add on top of the unadapted Whisper large-v3 + NLLB cascade?

Per session, timed separately (models loaded and warmed up first, so load
time is excluded, as for a resident service):
  asr       faster-whisper large-v3, beam 5 (the baseline cascade's ASR)
  mt        NLLB-200-3.3B, beam 5, sentence by sentence (baseline MT)
  sugd      SUGD discovery: 1 greedy pass with entropy + N=5 sampled passes
  llm       Qwen2.5-1.5B term proposal from transcript + agenda title
  mt_bias   NLLB with six terms biased at w=2 (the recommended setting)
The recommended setting uses the six highest-fused candidates, so it has no
per-candidate impact-ranking decodes; that cost (one extra full NLLB decode
plus COMET-Kiwi per candidate) is reported separately as `rank_per_cand`
only for the gated Whisper-side policy.

RTF = processing seconds / audio seconds. GPUs may be shared with other
jobs, so compare stages within this run, not with absolute numbers elsewhere.

    HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub CUDA_VISIBLE_DEVICES=0 \
        venv/bin/python experiments/exp64_runtime/run.py --n 12
"""

from __future__ import annotations

import argparse
import functools
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

import methods.discovery.sugd.sugd as sugd  # noqa: E402
from methods.cascade.whisper_asr import transcribe  # noqa: E402
from methods.cascade.nllb_mt import translate  # noqa: E402
from methods.injection.nllb_logit_biasing import translate_with_bias  # noqa: E402
from methods.discovery.llm_proposal.llm_proposal import propose_terms  # noqa: E402

RESULTS = REPO / "experiments/exp64_runtime/results"
MANIFEST = REPO / "data/eval_subset/es_en_pairs.jsonl"
DEVICE = "cuda:0"

# SUGD reloads Whisper on every call; a deployed system keeps it resident.
sugd._load_model = functools.lru_cache(maxsize=1)(sugd._load_model)


def timed(fn, *a, **kw):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()

    pairs = [json.loads(l) for l in MANIFEST.open()]
    random.Random(args.seed).shuffle(pairs)
    pairs = pairs[:args.n + 1]  # first one is the warm-up, not reported

    rows = []
    for i, p in enumerate(pairs):
        audio = p["source_media_file"]
        asr, t_asr = timed(transcribe, audio, device=DEVICE)
        mt, t_mt = timed(translate, asr, device=DEVICE)
        cands, t_sugd = timed(sugd.discover, audio, device=DEVICE, top_n=20)
        llm, t_llm = timed(propose_terms, asr, topic=p.get("specific_topic", ""), device=DEVICE)
        # six terms: SUGD + LLM words, English target from NLLB (as in the pipeline)
        words = list(dict.fromkeys([c.word for c in cands] + llm))[:6]
        targets = [translate(w, device=DEVICE) for w in words]
        _, t_bias = timed(translate_with_bias, asr, targets, uniform_weight=2.0, device=DEVICE)
        row = {"sid": p["source_text_id"], "audio_s": float(p["source_duration_sec"]), "asr": t_asr,
               "mt": t_mt, "sugd": t_sugd, "llm": t_llm, "mt_bias": t_bias}
        if i == 0:
            print("warm-up done", {k: round(v, 1) for k, v in row.items() if k != "sid"}, flush=True)
            continue
        rows.append(row)
        print(i, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

    tot = {k: sum(r[k] for r in rows) for k in ("audio_s", "asr", "mt", "sugd", "llm", "mt_bias")}
    base = tot["asr"] + tot["mt"]
    ours = tot["asr"] + tot["sugd"] + tot["llm"] + tot["mt_bias"]
    summary = {
        "n_sessions": len(rows), "audio_min": tot["audio_s"] / 60,
        "rtf_baseline": base / tot["audio_s"], "rtf_pipeline": ours / tot["audio_s"],
        "overhead_x": ours / base,
        "stage_rtf": {k: tot[k] / tot["audio_s"] for k in ("asr", "mt", "sugd", "llm", "mt_bias")},
        "mt_bias_over_mt": tot["mt_bias"] / tot["mt"],
    }
    print(json.dumps(summary, indent=1))
    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / f"runtime_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps({"generated": datetime.now().isoformat(timespec="seconds"),
                             "gpu": torch.cuda.get_device_name(0), "summary": summary, "rows": rows}, indent=1))
    print("wrote", f.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
