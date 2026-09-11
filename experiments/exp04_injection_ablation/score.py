"""exp04_injection_ablation: the two FIXED (non-dynamic) internal
baselines from thesis Ch.7 §7.4's ablation grid — "Prompt-only, fixed"
and "Logit-only, fixed, uniform weight".

Only these two rows are runnable without the dynamic policy's tau/beta
(Ch.6 S6.3.2, still unset, see docs/plan.md) — the dynamic,
confidence-gated row and the four external baselines are not attempted
here. Discovery is held fixed at the fused glossary (same as exp02's
`fused` condition), so this experiment isolates injection *mechanism*
(prompt vs. logit, both applied uniformly to every candidate) rather
than discovery or ranking.

"Prompt-only, fixed" is identical to exp02's already-computed `fused`
condition (same discovery, same mechanism, same injection call) and is
reused directly here rather than rerun. "Logit-only, fixed, uniform
weight" is new: every fused candidate biased via
`methods/injection/logit_biasing.py` at a single fixed weight (1.5,
chosen from the direct weight-sweep evidence in Ch.6's worked example --
weights up to 2.0 stayed coherent on that single-session test; 4.0
triggered degenerate repetition).

Usage
-----
    python experiments/exp04_injection_ablation/score.py --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from methods.cascade.nllb_mt import translate  # noqa: E402
from methods.eval.bleu_chrf import corpus_bleu, corpus_chrf  # noqa: E402
from methods.eval.comet_kiwi import corpus_comet_kiwi  # noqa: E402
from methods.eval.significance import paired_bootstrap_mean  # noqa: E402
from methods.eval.term_acc import term_acc  # noqa: E402
from methods.injection.logit_biasing import transcribe_with_bias  # noqa: E402

GLOSSARY_ROOT = REPO_ROOT / "data/glossaries/discovered/fused"
BASELINE_FILE = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
RESULTS_DIR = REPO_ROOT / "experiments/exp04_injection_ablation/results"
LOGS_ROOT = REPO_ROOT / "results/logs/exp04_injection_ablation"

LOGIT_UNIFORM_WEIGHT = 1.5


def fused_terms(source_text_id: str) -> list[str]:
    d = json.loads((GLOSSARY_ROOT / f"{source_text_id}.json").read_text())
    return [c["term"] for c in d["candidates"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--checkpoint", type=Path, default=None,
                     help="Per-session checkpoint (JSON list of per_utterance records); resumes from it if present. "
                          "Added after a real overnight OOM crash on a shared GPU lost 2h of unrecoverable compute.")
    args = ap.parse_args()

    if args.checkpoint is None:
        args.checkpoint = RESULTS_DIR / ".checkpoint_logit_only_fixed.json"

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_log_dir = LOGS_ROOT / f"logit_only_{timestamp}"
    run_log_dir.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    baseline = [json.loads(l) for l in BASELINE_FILE.open()]
    if args.limit:
        baseline = baseline[: args.limit]
    log(f"exp04 logit-only fixed (weight={LOGIT_UNIFORM_WEIGHT}): {len(baseline)} sessions")

    term_translation_cache: dict[str, str] = {}

    def english_terms(spanish_terms: list[str]) -> list[str]:
        out = []
        for t in spanish_terms:
            if t not in term_translation_cache:
                term_translation_cache[t] = translate(t, device=args.device).strip().rstrip(".").lower()
            out.append(term_translation_cache[t])
        return out

    per_utterance = []
    done_sids: set[str] = set()
    if args.checkpoint.exists():
        per_utterance = json.loads(args.checkpoint.read_text())
        done_sids = {u["source_text_id"] for u in per_utterance}
        log(f"Resuming from checkpoint {args.checkpoint}: {len(done_sids)}/{len(baseline)} sessions already done")

    t0 = time.time()
    for i, base in enumerate(baseline, 1):
        sid = base["source_text_id"]
        if sid in done_sids:
            continue
        terms = fused_terms(sid)
        weights = [LOGIT_UNIFORM_WEIGHT] * len(terms)

        asr_and_mt = transcribe_with_bias(base_audio_path(sid), terms, weights=weights, device=args.device)
        mt = translate(asr_and_mt, device=args.device)

        en_terms = english_terms(terms)
        ta = term_acc([base["reference_normalized"]], [mt], glossary=en_terms)
        per_utterance.append({
            "source_text_id": sid, "mt_output": mt,
            "term_acc_score": ta.score, "term_hits": ta.hits, "term_total": ta.total,
        })
        args.checkpoint.write_text(json.dumps(per_utterance, ensure_ascii=False))
        if i % 10 == 0 or i == len(baseline):
            log(f"[{i}/{len(baseline)}] {sid} termacc={ta.score:.3f} ({time.time()-t0:.0f}s elapsed)")

    sources = [b["source_normalized"] for b in baseline]
    hyps = [u["mt_output"] for u in per_utterance]
    refs = [b["reference_normalized"] for b in baseline]

    kiwi = corpus_comet_kiwi(sources, hyps, normalize=False, gpus=1 if args.device.startswith("cuda") else 0, device=args.device)
    bleu = corpus_bleu(refs, hyps, normalize=False)
    chrf = corpus_chrf(refs, hyps, normalize=False)
    total_hits = sum(u["term_hits"] for u in per_utterance)
    total_terms = sum(u["term_total"] for u in per_utterance)
    corpus_term_acc = total_hits / total_terms if total_terms else 0.0

    baseline_kiwi = [b["comet_kiwi"] for b in baseline]
    sig = paired_bootstrap_mean(kiwi["segment_scores"], baseline_kiwi)

    log(f"RESULT [logit_only_fixed]: TermAcc={corpus_term_acc:.4f} ({total_hits}/{total_terms}) "
        f"COMET-Kiwi={kiwi['system_score']:.4f} BLEU={bleu:.2f} chrF={chrf:.2f} "
        f"vs-baseline-delta={sig['delta']:.4f} p={sig['p_value']:.4f}")

    out = {
        "condition": "logit_only_fixed", "weight": LOGIT_UNIFORM_WEIGHT, "n_sessions": len(baseline),
        "term_acc": corpus_term_acc, "term_hits": total_hits, "term_total": total_terms,
        "comet_kiwi": kiwi["system_score"], "bleu": bleu, "chrf": chrf,
        "vs_baseline_comet_kiwi": sig, "per_utterance": per_utterance,
    }
    out_path = RESULTS_DIR / f"logit_only_fixed_{timestamp}.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    log(f"Written: {out_path}")
    (run_log_dir / "run.log").write_text("\n".join(log_lines) + "\n")


_MANIFEST_CACHE: dict[str, str] | None = None


def base_audio_path(source_text_id: str) -> str:
    global _MANIFEST_CACHE
    if _MANIFEST_CACHE is None:
        pairs = [json.loads(l) for l in (REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl").open()]
        _MANIFEST_CACHE = {p["source_text_id"]: p["source_media_file"] for p in pairs}
    return _MANIFEST_CACHE[source_text_id]


if __name__ == "__main__":
    main()
