"""exp08 -- Automatic fusion-weight optimization. Not one of the 5
planned experiments; added 2026-08-25 directly in response to advisor
feedback: exp02b found TF-IDF's inclusion in discovery fusion hurts
translation quality, but that fix (drop TF-IDF entirely) was a manual,
post-hoc observation, not something the fusion rule discovers on its
own. This experiment builds the automatic version: weighted reciprocal
rank fusion (`methods/discovery/fusion.weighted_rank_fusion`), searching
for the TF-IDF weight that a calibration split actually prefers, then
reporting the result on a disjoint held-out split -- so "the algorithm
learned to zero out TF-IDF" is a real, out-of-sample claim, not a
number tuned and reported on the same data.

Design
------
Deterministic seeded 126-session split: 40 calibration / 86 held-out
(seed=42). Grid search over w_tfidf in {0.0, 0.25, 0.5, 0.75, 1.0}, with
w_sugd = w_llm = 1.0 fixed (exp02b already established both individually
match or beat SUGD alone; the open question specific to Luis's feedback
is TF-IDF's weight, not a full 3-parameter search, which would need far
more compute than a single free-GPU night affords). For each weight,
build weighted-fusion glossaries for the calibration sessions only (pure
CPU, RRF recombination of already-computed raw candidate lists), score
via prompt-only injection (matching exp02/exp02b's own methodology,
holding ranking and dynamic injection out of scope for this specific
question). Pick the weight with the highest calibration COMET-Kiwi, then
build and score that single configuration on the held-out 86 sessions
for the reported, non-circular result.

Usage
-----
    python experiments/exp08_weighted_fusion/run.py --device cuda:0
    python experiments/exp08_weighted_fusion/run.py --device cuda:0 --stage calibrate
    python experiments/exp08_weighted_fusion/run.py --device cuda:0 --stage validate --best-weight 0.0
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

from methods.cascade.nllb_mt import translate  # noqa: E402
from methods.cascade.pipeline import run_cascade  # noqa: E402
from methods.cascade.whisper_asr import WhisperDecodeConfig  # noqa: E402
from methods.discovery.fusion import weighted_rank_fusion  # noqa: E402
from methods.eval.bleu_chrf import corpus_bleu, corpus_chrf  # noqa: E402
from methods.eval.comet_kiwi import corpus_comet_kiwi  # noqa: E402
from methods.eval.significance import paired_bootstrap_mean  # noqa: E402
from methods.eval.term_acc import term_acc  # noqa: E402
from methods.injection.prompt_biasing import build_prompt  # noqa: E402

GLOSSARY_ROOT = REPO_ROOT / "data/glossaries/discovered"
RESULTS_DIR = REPO_ROOT / "experiments/exp08_weighted_fusion/results"
BASELINE_FILE = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
MANIFEST = REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl"

N_CALIBRATION = 40
SEED = 42
TFIDF_WEIGHT_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]


def make_split() -> tuple[list[str], list[str]]:
    pairs = [json.loads(l) for l in MANIFEST.open()]
    sids = [p["source_text_id"] for p in pairs]
    rng = random.Random(SEED)
    shuffled = sids[:]
    rng.shuffle(shuffled)
    return shuffled[:N_CALIBRATION], shuffled[N_CALIBRATION:]


def build_weighted_glossary(sid: str, w_tfidf: float, top_n: int = 30) -> list[str]:
    sugd = json.loads((GLOSSARY_ROOT / "sugd" / f"{sid}.json").read_text())
    tfidf = json.loads((GLOSSARY_ROOT / "tfidf" / f"{sid}.json").read_text())
    llm = json.loads((GLOSSARY_ROOT / "llm_proposal" / f"{sid}.json").read_text())

    sugd_words = [c["word"] for c in sugd["candidates"]]
    tfidf_terms = [c["term"] for c in tfidf["candidates"]]
    llm_terms = list(llm["candidates"])

    fused = weighted_rank_fusion(
        {"sugd": sugd_words, "tfidf": tfidf_terms, "llm": llm_terms},
        weights={"sugd": 1.0, "tfidf": w_tfidf, "llm": 1.0},
    )
    return [t for t, _ in fused][:top_n]


def score_subset(sids: set[str], w_tfidf: float, device: str, log) -> dict:
    baseline = [json.loads(l) for l in BASELINE_FILE.open() if json.loads(l)["source_text_id"] in sids]
    from transformers import WhisperProcessor
    processor = WhisperProcessor.from_pretrained("openai/whisper-large-v3")

    manifest = {p["source_text_id"]: p["source_media_file"] for p in (json.loads(l) for l in MANIFEST.open())}
    term_cache: dict[str, str] = {}

    def english_terms(terms: list[str]) -> list[str]:
        out = []
        for t in terms:
            if t not in term_cache:
                term_cache[t] = translate(t, device=device).strip().rstrip(".").lower()
            out.append(term_cache[t])
        return out

    per_utterance = []
    t0 = time.time()
    for i, base in enumerate(baseline, 1):
        sid = base["source_text_id"]
        terms = build_weighted_glossary(sid, w_tfidf)
        prompt = build_prompt(terms, processor.tokenizer)
        result = run_cascade(
            manifest[sid], whisper_config=WhisperDecodeConfig(initial_prompt=prompt), device=device,
        )
        en_terms = english_terms(terms)
        ta = term_acc([base["reference_normalized"]], [result.mt_output], glossary=en_terms)
        per_utterance.append({
            "source_text_id": sid, "mt_output": result.mt_output,
            "term_hits": ta.hits, "term_total": ta.total,
        })
        if i % 10 == 0 or i == len(baseline):
            log(f"    [{i}/{len(baseline)}] {sid} termacc={ta.score:.3f}")

    sources = [b["source_normalized"] for b in baseline]
    hyps = [u["mt_output"] for u in per_utterance]
    refs = [b["reference_normalized"] for b in baseline]
    kiwi = corpus_comet_kiwi(sources, hyps, normalize=False, gpus=1 if device.startswith("cuda") else 0, device=device)
    bleu = corpus_bleu(refs, hyps, normalize=False)
    chrf = corpus_chrf(refs, hyps, normalize=False)
    total_hits = sum(u["term_hits"] for u in per_utterance)
    total_terms = sum(u["term_total"] for u in per_utterance)
    baseline_kiwi = [b["comet_kiwi"] for b in baseline]
    sig = paired_bootstrap_mean(kiwi["segment_scores"], baseline_kiwi)

    return {
        "w_tfidf": w_tfidf, "n_sessions": len(baseline),
        "term_acc": total_hits / total_terms if total_terms else 0.0,
        "term_hits": total_hits, "term_total": total_terms,
        "comet_kiwi": kiwi["system_score"], "bleu": bleu, "chrf": chrf,
        "vs_baseline": sig, "elapsed_sec": time.time() - t0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stage", choices=["calibrate", "validate", "both"], default="both")
    ap.add_argument("--best-weight", type=float, default=None, help="Required for --stage validate.")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    calib_sids, heldout_sids = make_split()
    log(f"Split: {len(calib_sids)} calibration / {len(heldout_sids)} held-out (seed={SEED})")

    best_weight = args.best_weight
    calib_results = []

    if args.stage in ("calibrate", "both"):
        for w in TFIDF_WEIGHT_GRID:
            log(f"=== calibration: w_tfidf={w} ===")
            r = score_subset(set(calib_sids), w, args.device, log)
            calib_results.append(r)
            log(f"  RESULT w_tfidf={w}: TermAcc={r['term_acc']:.4f} COMET-Kiwi={r['comet_kiwi']:.4f} "
                f"p={r['vs_baseline']['p_value']:.4f} ({r['elapsed_sec']:.0f}s)")
            (RESULTS_DIR / "calibration_results.json").write_text(json.dumps(calib_results, indent=2, ensure_ascii=False))

        best = max(calib_results, key=lambda r: r["comet_kiwi"])
        best_weight = best["w_tfidf"]
        log(f"\n=== Best w_tfidf on calibration set: {best_weight} (COMET-Kiwi={best['comet_kiwi']:.4f}) ===")

    if args.stage in ("validate", "both"):
        if best_weight is None:
            raise SystemExit("--best-weight required for --stage validate (or run --stage both)")
        log(f"\n=== held-out validation: w_tfidf={best_weight} on {len(heldout_sids)} sessions ===")
        result = score_subset(set(heldout_sids), best_weight, args.device, log)
        log(f"\nRESULT [held-out, w_tfidf={best_weight}]: TermAcc={result['term_acc']:.4f} "
            f"COMET-Kiwi={result['comet_kiwi']:.4f} BLEU={result['bleu']:.2f} chrF={result['chrf']:.2f} "
            f"delta={result['vs_baseline']['delta']:.4f} p={result['vs_baseline']['p_value']:.4f}")

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        out_path = RESULTS_DIR / f"heldout_result_w{best_weight}_{timestamp}.json"
        out_path.write_text(json.dumps({
            "best_weight": best_weight, "calibration_results": calib_results,
            "heldout_result": result, "calib_sids": calib_sids, "heldout_sids": heldout_sids,
        }, indent=2, ensure_ascii=False))
        log(f"Written: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
