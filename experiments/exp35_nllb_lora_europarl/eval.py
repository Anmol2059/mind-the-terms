"""exp35 step 3 -- evaluate the LoRA-NLLB trained baseline under exactly the
ICASSP protocol at the recommended, deployable operating point: the same
cached whisper-large-v3 ASR transcripts and the same six ASR-grounded
candidates per session as exp37, translated by the fine-tuned NLLB with and
without the translation-side bias (w=2). Paired against exp29's saved
untouched-NLLB translation; exp37's untouched-NLLB+bias arm is included
when its checkpoint is complete.

    HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub CUDA_VISIBLE_DEVICES=1 \
        python experiments/exp35_nllb_lora_europarl/eval.py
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

import methods.cascade.nllb_mt as nllb_mt  # noqa: E402
import methods.injection.nllb_logit_biasing as nllb_bias  # noqa: E402

import argparse

RESULTS = REPO / "experiments/exp35_nllb_lora_europarl/results"
ADAPTER = REPO / "models/nllb-lora-europarl"
R37 = REPO / "experiments/exp37_asr_grounded_w2/results"
MODEL = "facebook/nllb-200-3.3B"
DEVICE = "cuda:0"
MT_WEIGHT = 2.0

_ap = argparse.ArgumentParser(add_help=False)
_ap.add_argument("--asr-model", default="whisper-large-v3")
_args, _ = _ap.parse_known_args()
ASR_MODEL = _args.asr_model


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E34 = _load("exp34_run", REPO / "experiments/exp34_headline_quality_oracle/run.py")
E37 = _load("exp37_run", REPO / "experiments/exp37_asr_grounded_w2/run.py")


def load_finetuned(device: str):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, src_lang="spa_Latn")
    base = AutoModelForSeq2SeqLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()
    model = model.to(torch.float16).to(device).eval()
    return tok, model


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    tok_model = load_finetuned(DEVICE)
    # same sentence splitting, beam size and bias construction as the
    # untouched-NLLB arms; only the weights differ
    nllb_mt._load_model = lambda device="cuda": tok_model
    nllb_bias._load_model = lambda device="cuda": tok_model

    sessions = E34.E28.load_baseline()
    _, oracle = E34.term_lists(sessions)
    cache = json.loads(E34.TERM_CACHE.read_text())
    text, terms = E37.asr_grounded_terms(ASR_MODEL, cache)

    ck = RESULTS / f".checkpoint_eval_{ASR_MODEL}_w{MT_WEIGHT:g}_asrgrounded.json"
    recs = json.loads(ck.read_text()) if ck.exists() else {}
    sids = sorted(set(sessions) & set(text))
    t0 = time.time()
    for i, sid in enumerate(sids, 1):
        if sid in recs:
            continue
        plain = nllb_mt.translate(text[sid], device=DEVICE)
        biased = nllb_bias.translate_with_bias(text[sid], terms[sid], uniform_weight=MT_WEIGHT,
                                               device=DEVICE) if terms[sid] else plain
        recs[sid] = {"lora": plain, "lora_bias": biased}
        ck.write_text(json.dumps(recs))
        if i % 10 == 0:
            print(f"  {i}/{len(sids)}  {(time.time() - t0) / 60:.1f} min", flush=True)

    base = {r["source_text_id"]: r["asr0_mt0"]["mt"] for r in json.loads(E34.CKPTS[ASR_MODEL].read_text())}
    conds = {"nllb": base}
    ck37 = R37 / f".checkpoint_{ASR_MODEL}_w{MT_WEIGHT:g}.json"
    if ck37.exists():
        b37 = json.loads(ck37.read_text())
        if len(b37) >= len(sids):
            conds[f"nllb+bias(w={MT_WEIGHT:g})"] = b37
    conds["nllb-lora"] = {s: recs[s]["lora"] for s in recs}
    conds[f"nllb-lora+bias(w={MT_WEIGHT:g})"] = {s: recs[s]["lora_bias"] for s in recs}
    res = E34.score_conditions(sessions, conds, "nllb", terms, oracle)
    E34.print_table(f"{ASR_MODEL} ASR; NLLB vs LoRA-NLLB (Europarl), w={MT_WEIGHT:g}, ASR-grounded", res, "nllb")
    stats_f = ADAPTER / "train_stats.json"
    report = {"generated": datetime.now().isoformat(timespec="seconds"),
              "mt_weight": MT_WEIGHT, "asr_model": ASR_MODEL,
              "term_pool": "six highest-fused candidates present in the Whisper transcript (deployable)",
              "train_stats": json.loads(stats_f.read_text()) if stats_f.exists() else None,
              "results": res}
    f = RESULTS / f"lora_nllb_eval_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {f.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
