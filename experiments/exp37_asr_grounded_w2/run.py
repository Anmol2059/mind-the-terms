"""exp37 -- the deployable version of the recommended operating point.

exp32/exp36 choose the six injected terms by checking fused candidates
against the GOLD Spanish transcript, which a deployed system does not have
(and ASR-grounding picks the same six-term list in only 56-72 of 126
sessions). Here candidates are grounded against the system's own Whisper
transcript, which is available at inference, and injected into NLLB's
decoder at w=2, for all three Whisper scales.

The unbiased arm does not depend on the term list, so exp29's saved
unbiased translation (same ASR checkpoint, same NLLB) is reused; only the
biased arm is decoded. Scored exactly like exp34/exp36.

    HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub CUDA_VISIBLE_DEVICES=1 \
        python experiments/exp37_asr_grounded_w2/run.py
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

import methods.injection.nllb_logit_biasing as nllb_bias  # noqa: E402

RESULTS = REPO / "experiments/exp37_asr_grounded_w2/results"
MODELS = ["whisper-large-v3", "whisper-small", "whisper-base"]
WEIGHT, BUDGET, DEVICE = 2.0, 6, "cuda:0"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E34 = _load("exp34_run", REPO / "experiments/exp34_headline_quality_oracle/run.py")
E32 = _load("exp32_run", REPO / "experiments/exp32_mt_sweep/run.py")


def asr_grounded_terms(model: str, cache: dict) -> tuple[dict, dict]:
    """(ASR transcript per session, six ASR-grounded English targets per session)."""
    asr = E32.load_asr_checkpoint(model, "fused_sugd_llm")
    text = {s: r["baseline"]["asr"] for s, r in asr.items()}
    terms = {s: E32.grounded_en_terms(s, "fused_sugd_llm", text[s], cache, BUDGET) for s in text}
    return text, terms


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    sessions = E34.E28.load_baseline()
    _, oracle = E34.term_lists(sessions)
    cache = json.loads(E34.TERM_CACHE.read_text())
    report = {"generated": datetime.now().isoformat(timespec="seconds"), "weight": WEIGHT,
              "budget": BUDGET, "selection": "six highest-fused candidates present in the "
              "Whisper transcript (deployable)", "models": {}}

    for model in MODELS:
        text, terms = asr_grounded_terms(model, cache)
        base = {r["source_text_id"]: r["asr0_mt0"]["mt"]
                for r in json.loads(E34.CKPTS[model].read_text())}
        ck = RESULTS / f".checkpoint_{model}_w{WEIGHT:g}.json"
        recs = json.loads(ck.read_text()) if ck.exists() else {}
        sids = sorted(set(sessions) & set(text) & set(base))
        t0 = time.time()
        print(f"\n{model}: decoding biased arm for {len(sids) - len(recs)} sessions", flush=True)
        for i, sid in enumerate(sids, 1):
            if sid in recs:
                continue
            recs[sid] = nllb_bias.translate_with_bias(
                text[sid], terms[sid], uniform_weight=WEIGHT, device=DEVICE) if terms[sid] else base[sid]
            ck.write_text(json.dumps(recs))
            if i % 20 == 0:
                print(f"  {i}/{len(sids)}  {(time.time() - t0) / 60:.1f} min", flush=True)

        conds = {"nllb": {s: base[s] for s in sids},
                 f"nllb+bias(w={WEIGHT:g})": {s: recs[s] for s in sids}}
        res = E34.score_conditions(sessions, conds, "nllb", terms, oracle)
        E34.print_table(f"{model}, ASR-grounded selection", res, "nllb")
        report["models"][model] = res

    f = RESULTS / f"asr_grounded_w2_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {f.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
