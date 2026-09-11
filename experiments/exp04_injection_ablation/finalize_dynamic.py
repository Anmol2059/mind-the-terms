"""Combine 2 GPU-sharded checkpoints from score_dynamic.py --num-shards 2
into one final corpus-level scored result, once both shards are complete.

Usage
-----
    python experiments/exp04_injection_ablation/finalize_dynamic.py \
        --glossary sugd --tau 0.01 --beta 100.0 --num-shards 2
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
from methods.eval.comet_kiwi import corpus_comet_kiwi  # noqa: E402
from methods.eval.significance import paired_bootstrap_mean  # noqa: E402

BASELINE_FILE = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
RESULTS_DIR = REPO_ROOT / "experiments/exp04_injection_ablation/results"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glossary", choices=["fused", "sugd", "fused_sugd_llm", "ragm", "fused_sugd_llm_roundtrip"], required=True)
    ap.add_argument("--tau", type=float, required=True)
    ap.add_argument("--beta", type=float, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--limit", type=int, default=None, help="Must match the --limit used when launching the shards, if any.")
    ap.add_argument("--device", default="cuda", help="For COMET-Kiwi GPU scoring.")
    args = ap.parse_args()

    all_baseline = [json.loads(l) for l in BASELINE_FILE.open()]
    if args.limit:
        all_baseline = all_baseline[: args.limit]

    per_utterance: list[dict] = []
    for shard in range(args.num_shards):
        ckpt = RESULTS_DIR / f".checkpoint_dynamic_{args.glossary}_tau{args.tau}_beta{args.beta}_shard{shard}of{args.num_shards}.json"
        if not ckpt.exists():
            print(f"MISSING: {ckpt} -- shard {shard} not done yet, cannot finalize.")
            return 1
        shard_data = json.loads(ckpt.read_text())
        print(f"shard {shard}: {len(shard_data)} sessions from {ckpt}")
        per_utterance.extend(shard_data)

    by_sid = {u["source_text_id"]: u for u in per_utterance}
    missing = [b["source_text_id"] for b in all_baseline if b["source_text_id"] not in by_sid]
    if missing:
        print(f"INCOMPLETE: {len(missing)}/{len(all_baseline)} sessions not yet done across all shards: {missing[:5]}{'...' if len(missing) > 5 else ''}")
        return 1

    per_utterance = [by_sid[b["source_text_id"]] for b in all_baseline]  # restore baseline order

    sources = [b["source_normalized"] for b in all_baseline]
    hyps = [u["mt_output"] for u in per_utterance]
    refs = [b["reference_normalized"] for b in all_baseline]

    kiwi = corpus_comet_kiwi(sources, hyps, normalize=False, gpus=1 if args.device.startswith("cuda") else 0, device=args.device)
    bleu = corpus_bleu(refs, hyps, normalize=False)
    chrf = corpus_chrf(refs, hyps, normalize=False)
    total_hits = sum(u["term_hits"] for u in per_utterance)
    total_terms = sum(u["term_total"] for u in per_utterance)
    corpus_term_acc = total_hits / total_terms if total_terms else 0.0

    baseline_kiwi = [b["comet_kiwi"] for b in all_baseline]
    sig = paired_bootstrap_mean(kiwi["segment_scores"], baseline_kiwi)

    n_prompt_tier_total = sum(u["n_prompt_tier"] for u in per_utterance)
    n_logit_tier_total = sum(u["n_logit_tier"] for u in per_utterance)

    print(f"RESULT [dynamic glossary={args.glossary} tau={args.tau} beta={args.beta}]: "
          f"TermAcc={corpus_term_acc:.4f} ({total_hits}/{total_terms}) COMET-Kiwi={kiwi['system_score']:.4f} "
          f"BLEU={bleu:.2f} chrF={chrf:.2f} vs-baseline-delta={sig['delta']:.4f} p={sig['p_value']:.4f} "
          f"avg_prompt_tier={n_prompt_tier_total/len(all_baseline):.1f} avg_logit_tier={n_logit_tier_total/len(all_baseline):.1f}")

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_path = RESULTS_DIR / f"dynamic_{args.glossary}_tau{args.tau}_beta{args.beta}_{timestamp}.json"
    out_path.write_text(json.dumps({
        "condition": "dynamic", "glossary": args.glossary, "tau": args.tau, "beta": args.beta,
        "n_sessions": len(all_baseline),
        "term_acc": corpus_term_acc, "term_hits": total_hits, "term_total": total_terms,
        "comet_kiwi": kiwi["system_score"], "bleu": bleu, "chrf": chrf,
        "vs_baseline_comet_kiwi": sig,
        "avg_prompt_tier": n_prompt_tier_total / len(all_baseline),
        "avg_logit_tier": n_logit_tier_total / len(all_baseline),
        "per_utterance": per_utterance,
    }, indent=2, ensure_ascii=False))
    print(f"Written: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
