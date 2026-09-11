"""exp01_baseline: run each system (cascade, SeamlessM4T v2) over the full
ES->EN eval subset, no glossary adaptation, and score against the
composite protocol.

This is the reproducibility check on the whole eval pipeline, not just a
number-recording exercise: thesis Ch.7 S7.1 reports specific numbers for
both arms, and this script re-derives them from real audio through this
repo's own code, so any bug in normalization/metrics/model wiring shows up
as a mismatch against a known target instead of silently propagating into
exp02-05.

Loads the model(s) for the selected arm exactly once (checkpoint I/O on
this filesystem is slow on a cold cache, so reloading per utterance is not
an option; this script's whole point is to amortize that cost over all
126 pairs in one process).

Usage
-----
    python experiments/exp01_baseline/run.py --arm cascade
    python experiments/exp01_baseline/run.py --arm seamless
    python experiments/exp01_baseline/run.py --arm cascade --limit 5   # quick check
    python experiments/exp01_baseline/run.py --arm cascade --no-comet  # fast, skip COMET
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

from methods.eval.bleu_chrf import corpus_bleu, corpus_chrf  # noqa: E402
from methods.eval.normalization import normalize_epic_transcript  # noqa: E402

EXPERIMENT_DIR = REPO_ROOT / "experiments" / "exp01_baseline"
RESULTS_DIR = EXPERIMENT_DIR / "results"
LOGS_ROOT = REPO_ROOT / "results" / "logs" / "exp01_baseline"
TABLES_DIR = REPO_ROOT / "results" / "tables"

THESIS_REPORTED = {
    "cascade": {"bleu": 16.67, "chrf": 59.24, "comet_da": 0.715, "comet_kiwi": 0.531, "term_acc": 0.7828, "composite": 0.558},
    "seamless": {"bleu": 12.01, "chrf": 45.38, "comet_da": 0.665, "comet_kiwi": 0.481, "term_acc": 0.4944, "composite": 0.443},
}


def load_manifest(path: Path, limit: int | None) -> list[dict]:
    pairs = [json.loads(line) for line in path.open()]
    return pairs[:limit] if limit else pairs


def run_one_utterance(arm: str, audio_path: str, device: str) -> tuple[str, str]:
    """Returns (asr_transcript_or_empty, mt_output) for the selected arm.

    Cascade produces a real intermediate ASR transcript; SeamlessM4T v2 is
    end-to-end and has no separate ASR text, so that field is left empty.
    """
    if arm == "cascade":
        from methods.cascade.pipeline import run_cascade

        result = run_cascade(audio_path, device=device)
        return result.asr_transcript, result.mt_output
    elif arm == "seamless":
        from methods.seamlessm4t.seamless_m4t import translate_speech

        return "", translate_speech(audio_path, device=device)
    else:
        raise ValueError(f"Unknown arm: {arm}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["cascade", "seamless"], required=True)
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl")
    ap.add_argument("--limit", type=int, default=None, help="Run on first N pairs only (smoke test).")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--comet", dest="run_comet", action="store_true", default=True)
    ap.add_argument("--no-comet", dest="run_comet", action="store_false")
    args = ap.parse_args()

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_log_dir = LOGS_ROOT / f"{args.arm}_{timestamp}"
    run_log_dir.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    pairs = load_manifest(args.manifest, args.limit)
    log(f"exp01_baseline [{args.arm}]: {len(pairs)} ES->EN pairs from {args.manifest}")

    per_utterance = []
    t_start = time.time()

    for i, p in enumerate(pairs, 1):
        t0 = time.time()
        asr_transcript, mt_output = run_one_utterance(args.arm, p["source_media_file"], args.device)
        ref = normalize_epic_transcript(open(p["target_transcript_file"], encoding="utf-8").read())
        src = normalize_epic_transcript(open(p["source_transcript_file"], encoding="utf-8").read())
        elapsed = time.time() - t0

        per_utterance.append({
            "source_text_id": p["source_text_id"],
            "target_text_id": p["target_text_id"],
            "source_duration_sec": p["source_duration_sec"],
            "source_normalized": src,
            "asr_transcript": asr_transcript,
            "mt_output": mt_output,
            "reference_normalized": ref,
            "elapsed_sec": round(elapsed, 2),
        })
        log(f"[{i}/{len(pairs)}] {p['source_text_id']} ({p['source_duration_sec']}s audio, {elapsed:.1f}s to process)")

    total_elapsed = time.time() - t_start
    log(f"{args.arm} pass complete: {len(pairs)} utterances in {total_elapsed:.1f}s "
        f"({total_elapsed / max(len(pairs), 1):.1f}s/utterance avg)")

    # --- Scoring ---
    sources = [u["source_normalized"] for u in per_utterance]
    hyps = [u["mt_output"] for u in per_utterance]
    refs = [u["reference_normalized"] for u in per_utterance]

    log("Scoring: BLEU / chrF ...")
    bleu = corpus_bleu(refs, hyps, normalize=False)  # already normalized above
    chrf = corpus_chrf(refs, hyps, normalize=False)
    # TermAcc needs a real domain glossary (methods/discovery/, exp02) —
    # scoring against an empty glossary is meaningless (0/0), so this stays
    # unset here rather than reporting a misleading 0.0.
    ta_score = None

    metrics: dict = {"bleu": bleu, "chrf": chrf, "term_acc": ta_score}

    if args.run_comet:
        log("Scoring: COMET-DA / COMET-Kiwi ... (this is the slow part)")
        from methods.eval.comet_da import corpus_comet_da
        from methods.eval.comet_kiwi import corpus_comet_kiwi

        kiwi = corpus_comet_kiwi(sources, hyps, normalize=False, gpus=1 if args.device == "cuda" else 0, device=args.device)
        da = corpus_comet_da(sources, refs, hyps, normalize=False, gpus=1 if args.device == "cuda" else 0)
        metrics["comet_kiwi"] = kiwi["system_score"]
        metrics["comet_da"] = da["system_score"]
        for u, ks, ds in zip(per_utterance, kiwi["segment_scores"], da["segment_scores"]):
            u["comet_kiwi"] = ks
            u["comet_da"] = ds
    else:
        metrics["comet_kiwi"] = None
        metrics["comet_da"] = None

    log(f"Results [{args.arm}]: BLEU={bleu:.2f} chrF={chrf:.2f} "
        f"COMET-DA={metrics['comet_da']} COMET-Kiwi={metrics['comet_kiwi']} "
        f"TermAcc={ta_score}")

    # --- Write outputs ---
    per_utterance_path = RESULTS_DIR / f"per_utterance_{args.arm}_{timestamp}.jsonl"
    with per_utterance_path.open("w") as f:
        for u in per_utterance:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")
    log(f"Per-utterance output written to {per_utterance_path}")

    summary_path = RESULTS_DIR / f"summary_{args.arm}_{timestamp}.json"
    summary = {
        "experiment": "exp01_baseline",
        "arm": args.arm,
        "timestamp": timestamp,
        "n_pairs": len(pairs),
        "total_elapsed_sec": round(total_elapsed, 1),
        "metrics": metrics,
        "thesis_reported": THESIS_REPORTED[args.arm],
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    log(f"Summary written to {summary_path}")

    log_path = run_log_dir / "run.log"
    log_path.write_text("\n".join(log_lines) + "\n")
    (run_log_dir / "config.yaml").write_text(
        f"arm: {args.arm}\nmanifest: {args.manifest}\nlimit: {args.limit}\n"
        f"device: {args.device}\nrun_comet: {args.run_comet}\n"
    )
    print(f"\nFull run log copied to {log_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
