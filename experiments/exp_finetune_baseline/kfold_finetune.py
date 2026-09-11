"""K-fold cross-validated LoRA fine-tuning comparison — a more rigorous
version of `train_lora.py` + `run.py`'s single-split comparison, added
after the user correctly pointed out that a single arbitrary 20-session
train / 106-session eval split is a weak basis for a "no significant
effect" claim.

Why K-fold over the 20 training-eligible sessions specifically, not a
larger pool: Whisper's fixed 30-second input window means training
audio longer than 30s would silently mismatch against its (longer)
label transcript (see `split.py`'s docstring) — exactly 20 of the 126
ES->EN sessions are <=30s, a hard corpus constraint, not an engineering
shortcut. K-fold CV cannot manufacture more eligible training audio,
but it CAN answer a different, real question: is the "no significant
effect" finding a property of fine-tuning at this data scale in
general, or an artifact of which specific 20-of-20 (well, 16-of-20 per
fold) sessions happened to end up in the training set?

Design: K=5 folds over the 20 training-eligible sessions (4 held out
per fold, 16 used for training). Each fold trains a fresh LoRA adapter
from scratch (same hyperparameters as the original single-split run —
r=8, alpha=16, 5 epochs) on its 16 sessions, then scores that adapter
against the baseline on the SAME FIXED 106-session held-out set every
time, so all 5 folds are directly comparable. Reports the delta and
significance per fold, plus the mean +/- std across folds.

Checkpointed at two granularities: per-fold (skips already-trained
adapters and already-scored folds entirely on restart) and per-session
within a fold's scoring pass (via score_lora's own checkpoint_path),
since this is a many-hour unattended run and GPU contention on this
shared machine has already caused real crashes this session.

Usage
-----
    python experiments/exp_finetune_baseline/kfold_finetune.py --device cuda:0
    python experiments/exp_finetune_baseline/kfold_finetune.py --device cuda:0 --k-folds 5 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from experiments.exp_finetune_baseline.run import score_lora  # noqa: E402
from experiments.exp_finetune_baseline.train_lora import train_lora  # noqa: E402

MANIFEST = REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl"
EVAL_SPLIT = REPO_ROOT / "data/eval_subset/finetune_eval_split.jsonl"
BASELINE_FILE = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
RESULTS_DIR = REPO_ROOT / "experiments/exp_finetune_baseline/results"
MODELS_DIR = REPO_ROOT / "models"

MAX_TRAIN_DURATION_SEC = 30


def make_folds(k: int, seed: int) -> list[list[dict]]:
    """K roughly-equal folds of the 20 <=30s-duration sessions, seeded shuffle."""
    pairs = [json.loads(l) for l in MANIFEST.open()]
    eligible = [p for p in pairs if (p["source_duration_sec"] or 9999) <= MAX_TRAIN_DURATION_SEC]
    rng = random.Random(seed)
    shuffled = eligible[:]
    rng.shuffle(shuffled)
    folds = [shuffled[i::k] for i in range(k)]
    return folds


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--k-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_DIR / f"kfold_run_{time.strftime('%Y-%m-%d_%H-%M-%S')}.log"
    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)
        log_path.write_text("\n".join(log_lines) + "\n")

    folds = make_folds(args.k_folds, args.seed)
    log(f"K={args.k_folds} folds (seed={args.seed}): sizes = {[len(f) for f in folds]}")

    eval_pairs_list = [json.loads(l) for l in EVAL_SPLIT.open()]
    baseline_all = [json.loads(l) for l in BASELINE_FILE.open()]

    fold_results = []
    for k in range(args.k_folds):
        held_out = folds[k]
        train_pairs = [p for i, f in enumerate(folds) if i != k for p in f]
        held_out_ids = [p["source_text_id"] for p in held_out]
        log(f"=== fold {k}/{args.k_folds}: train on {len(train_pairs)} sessions, "
            f"held out {held_out_ids} ===")

        fold_result_path = RESULTS_DIR / f"kfold_{k}of{args.k_folds}_seed{args.seed}.json"
        if fold_result_path.exists():
            log(f"fold {k}: result already exists at {fold_result_path}, skipping")
            fold_results.append(json.loads(fold_result_path.read_text()))
            continue

        adapter_dir = MODELS_DIR / f"whisper-lora-epic-kfold{k}of{args.k_folds}-seed{args.seed}"
        if (adapter_dir / "adapter_model.safetensors").exists() or (adapter_dir / "adapter_model.bin").exists():
            log(f"fold {k}: adapter already trained at {adapter_dir}, skipping training")
        else:
            log(f"fold {k}: training LoRA adapter...")
            t0 = time.time()
            train_lora(train_pairs, adapter_dir, device=args.device)
            log(f"fold {k}: training done in {time.time()-t0:.0f}s")

        checkpoint_path = RESULTS_DIR / f".checkpoint_kfold_{k}of{args.k_folds}_seed{args.seed}.json"
        log(f"fold {k}: scoring against baseline on {len(eval_pairs_list)}-session held-out eval set...")
        t0 = time.time()
        result = score_lora(
            adapter_dir, eval_pairs_list, baseline_all,
            device=args.device, checkpoint_path=checkpoint_path, log=log,
        )
        result["fold"] = k
        result["held_out_train_sessions"] = held_out_ids
        log(f"fold {k}: scoring done in {time.time()-t0:.0f}s")

        fold_result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        log(f"fold {k}: written to {fold_result_path}")
        fold_results.append(result)

    deltas = [r["lora_vs_baseline_significance"]["delta"] for r in fold_results]
    p_values = [r["lora_vs_baseline_significance"]["p_value"] for r in fold_results]
    mean_delta = sum(deltas) / len(deltas)
    std_delta = (sum((d - mean_delta) ** 2 for d in deltas) / len(deltas)) ** 0.5
    n_significant = sum(1 for p in p_values if p < 0.05)

    log(f"\n=== K-FOLD SUMMARY ({args.k_folds} folds) ===")
    log(f"Per-fold COMET-Kiwi delta: {[f'{d:.4f}' for d in deltas]}")
    log(f"Per-fold p-value:          {[f'{p:.4f}' for p in p_values]}")
    log(f"Mean delta: {mean_delta:.4f} +/- {std_delta:.4f} (std across folds)")
    log(f"Folds with p<0.05: {n_significant}/{args.k_folds}")

    summary = {
        "k_folds": args.k_folds, "seed": args.seed,
        "mean_delta": mean_delta, "std_delta": std_delta,
        "n_significant_folds": n_significant,
        "per_fold": fold_results,
    }
    summary_path = RESULTS_DIR / f"kfold_summary_seed{args.seed}_{time.strftime('%Y-%m-%d_%H-%M-%S')}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log(f"Summary written: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
