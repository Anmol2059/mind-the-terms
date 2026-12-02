"""exp47 -- does the MT-side glossary bias transfer to a newer MT model?

Same setup as exp37 (Table 3's recommended operating point): the six
highest-fused SUGD+LLM candidates grounded in the system's own Whisper
transcript and their cached English targets -- but the translation model is
SeamlessM4T v2's text-to-text decoder instead of NLLB-200-3.3B.

A smoke test (2026-09-15) showed the bias reaches Seamless's decoder (a +50
probe forces the token) but Seamless is far more confident than NLLB: a
single-token swap NLLB makes at w=8 does not happen in Seamless at w=8. So
w=2 alone could under-state the effect; this sweeps w in {2, 4, 8}.

Arms are decoded in separate processes so two GPUs can share the work, then
scored together:

    HF_HUB_CACHE=... CUDA_VISIBLE_DEVICES=0 venv/bin/python run.py whisper-large-v3 decode base 2
    HF_HUB_CACHE=... CUDA_VISIBLE_DEVICES=1 venv/bin/python run.py whisper-large-v3 decode 4 8
    HF_HUB_CACHE=... CUDA_VISIBLE_DEVICES=0 venv/bin/python run.py whisper-large-v3 score
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import methods.injection.seamless_logit_biasing as seamless_bias  # noqa: E402

RESULTS = REPO / "experiments/exp47_seamless_mt_bias/results"
DEVICE = "cuda:0"
BASE = "seamless"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E37 = _load("exp37_run", REPO / "experiments/exp37_asr_grounded_w2/run.py")
E34 = E37.E34


def arm_name(arm: str) -> str:
    return BASE if arm == "base" else f"seamless+bias(w={float(arm):g})"


def checkpoint(model: str, arm: str) -> Path:
    return RESULTS / f".checkpoint_{model}_{arm_name(arm)}.json"


def decode_arm(model: str, arm: str, sids: list[str], text: dict, terms: dict) -> None:
    ck = checkpoint(model, arm)
    recs = json.loads(ck.read_text()) if ck.exists() else {}
    t0 = time.time()
    for i, sid in enumerate(sids, 1):
        if sid not in recs:
            if arm == "base" or not terms[sid]:
                recs[sid] = seamless_bias.translate(text[sid], (), device=DEVICE)
            else:
                recs[sid] = seamless_bias.translate(text[sid], terms[sid], float(arm), device=DEVICE)
            ck.write_text(json.dumps(recs))
        if i % 20 == 0:
            print(f"{model} {arm_name(arm)}: {i}/{len(sids)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"{model} {arm_name(arm)}: done", flush=True)


def main() -> int:
    model, mode, arms = sys.argv[1], sys.argv[2], sys.argv[3:]
    RESULTS.mkdir(parents=True, exist_ok=True)
    sessions = E34.E28.load_baseline()
    cache = json.loads(E34.TERM_CACHE.read_text())
    text, terms = E37.asr_grounded_terms(model, cache)
    sids = sorted(set(sessions) & set(text))

    if mode == "decode":
        for arm in arms:
            decode_arm(model, arm, sids, text, terms)
        return 0

    _, oracle = E34.term_lists(sessions)
    conds = {}
    for arm in ["base", "2", "4", "8"]:
        ck = checkpoint(model, arm)
        recs = json.loads(ck.read_text()) if ck.exists() else {}
        if all(s in recs for s in sids):
            conds[arm_name(arm)] = {s: recs[s] for s in sids}
        else:
            print(f"skipping {arm_name(arm)}: {len(recs)}/{len(sids)} decoded")
    res = E34.score_conditions(sessions, conds, BASE, terms, oracle)
    E34.print_table(f"{model}, SeamlessM4T v2 T2TT, ASR-grounded selection", res, BASE)
    f = RESULTS / f"seamless_mt_bias_{model}_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps({"generated": datetime.now().isoformat(timespec="seconds"),
                             "model": model, "mt": seamless_bias.MODEL_NAME,
                             "selection": "six highest-fused SUGD+LLM candidates present in the "
                             "Whisper transcript (as exp37)", "results": res}, indent=1))
    print(f"wrote {f.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
