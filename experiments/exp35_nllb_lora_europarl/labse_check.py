"""LaBSE semantic-similarity check across all 4 LoRA-comparison conditions
(nllb, nllb+bias, nllb-lora, nllb-lora+bias), replacing COMET-Kiwi as the
paper's Figure 4 right panel: Kiwi barely moves across these conditions and
isn't the paper's genuinely strong secondary result -- LaBSE is, and this
computes it properly for this specific 4-way comparison rather than reusing
exp41's separate before/after-only numbers. CPU only.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from methods.eval.labse_sim import cosine_similarity  # noqa: E402
from methods.eval.significance import paired_bootstrap_mean  # noqa: E402
from methods.eval.normalization import normalize_epic_transcript  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E34 = _load("exp34_run", REPO / "experiments/exp34_headline_quality_oracle/run.py")
R37 = REPO / "experiments/exp37_asr_grounded_w2/results"
R35 = REPO / "experiments/exp35_nllb_lora_europarl/results"


def main() -> int:
    sessions = E34.E28.load_baseline()
    base = {r["source_text_id"]: r["asr0_mt0"]["mt"] for r in json.loads(E34.CKPTS["whisper-large-v3"].read_text())}
    bias = json.loads((R37 / ".checkpoint_whisper-large-v3_w2.json").read_text())
    lora_ck = json.loads((R35 / ".checkpoint_eval_whisper-large-v3_w2_asrgrounded.json").read_text())

    sids = sorted(set(sessions) & set(base) & set(bias) & set(lora_ck))
    print(f"{len(sids)} sessions")

    src = [sessions[s]["source"] for s in sids]
    ref = [normalize_epic_transcript(sessions[s]["reference"]) for s in sids]
    conditions = {
        "nllb": [normalize_epic_transcript(base[s]) for s in sids],
        "nllb+bias": [normalize_epic_transcript(bias[s]) for s in sids],
        "nllb-lora": [normalize_epic_transcript(lora_ck[s]["lora"]) for s in sids],
        "nllb-lora+bias": [normalize_epic_transcript(lora_ck[s]["lora_bias"]) for s in sids],
    }

    print("computing LaBSE (loads model once)...", flush=True)
    report = {"n": len(sids), "conditions": {}}
    ref_hyp_cache = {}
    for name, hyp in conditions.items():
        ref_vs_hyp = cosine_similarity(ref, hyp)
        src_vs_hyp = cosine_similarity(src, hyp)
        ref_hyp_cache[name] = (ref_vs_hyp, src_vs_hyp)
        report["conditions"][name] = {
            "ref_vs_hyp_mean": sum(ref_vs_hyp) / len(sids),
            "src_vs_hyp_mean": sum(src_vs_hyp) / len(sids),
        }

    # significance: each condition vs "nllb" (untouched) baseline, and lora+bias vs lora alone
    pairs = [("nllb+bias", "nllb"), ("nllb-lora", "nllb"), ("nllb-lora+bias", "nllb-lora")]
    for a, b in pairs:
        ref_a, src_a = ref_hyp_cache[a]
        ref_b, src_b = ref_hyp_cache[b]
        ref_stats = paired_bootstrap_mean(ref_a, ref_b)
        src_stats = paired_bootstrap_mean(src_a, src_b)
        report["conditions"][a][f"ref_vs_hyp_delta_from_{b}"] = ref_stats["delta"]
        report["conditions"][a][f"ref_vs_hyp_p_from_{b}"] = ref_stats["p_value"]
        report["conditions"][a][f"src_vs_hyp_delta_from_{b}"] = src_stats["delta"]
        report["conditions"][a][f"src_vs_hyp_p_from_{b}"] = src_stats["p_value"]

    print(json.dumps(report, indent=1))
    out = R35 / "labse_4way_comparison.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
