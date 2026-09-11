"""exp03_ranking: compare 3 ranking conditions, discovery + injection
mechanism held fixed (thesis Ch.7 S7.3).

Discovery is fixed to the fused glossary (`data/glossaries/discovered/fused/`);
injection mechanism is fixed to prompt-based biasing (same reasoning as
exp02_discovery_fusion/score.py — the dynamic policy's tau/beta are still
unset). What varies across conditions is only the *order* the fused
candidates are injected in:

- **Unranked**: RRF fusion order, as produced by `methods/discovery/fusion.py`.
- **ASR-side (WER proxy)**: re-ordered by `methods/ranking/asr_side_wer.py`
  (terms missing from the baseline ASR transcript ranked first).
- **COMET-Kiwi delta**: re-ordered by `methods/ranking/comet_kiwi_delta.py`,
  computed on the top-N candidates per session (N=6, see that module's
  docstring for the compute-budget reasoning) and appended after the
  ranked top-N.

Ranking order matters even under a fixed prompt-only mechanism because
`build_prompt` truncates to Whisper's 224-token cap and places
highest-ranked terms last (closest to the decoding position, exploiting
the late-position attention bias) — so which terms survive truncation,
and where they sit in the final prompt, differs by ranking condition,
which is exactly the effect this experiment is designed to isolate.

Usage
-----
    python experiments/exp03_ranking/run.py --conditions unranked,wer
    python experiments/exp03_ranking/run.py --conditions comet_delta --device cuda:1 --limit 40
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
from methods.cascade.pipeline import run_cascade  # noqa: E402
from methods.cascade.whisper_asr import WhisperDecodeConfig  # noqa: E402
from methods.eval.bleu_chrf import corpus_bleu, corpus_chrf  # noqa: E402
from methods.eval.comet_kiwi import corpus_comet_kiwi  # noqa: E402
from methods.eval.significance import paired_bootstrap_mean  # noqa: E402
from methods.eval.term_acc import term_acc  # noqa: E402
from methods.injection.prompt_biasing import build_prompt  # noqa: E402
from methods.ranking.asr_side_wer import rank_by_asr_wer  # noqa: E402
from methods.ranking.comet_kiwi_delta import rank_by_comet_kiwi_delta  # noqa: E402

GLOSSARY_ROOT = REPO_ROOT / "data" / "glossaries" / "discovered" / "fused"
RESULTS_DIR = REPO_ROOT / "experiments" / "exp03_ranking" / "results"
LOGS_ROOT = REPO_ROOT / "results" / "logs" / "exp03_ranking"
BASELINE_FILE = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"

CONDITIONS = ["unranked", "wer", "comet_delta"]


def fused_terms(source_text_id: str) -> list[str]:
    d = json.loads((GLOSSARY_ROOT / f"{source_text_id}.json").read_text())
    return [c["term"] for c in d["candidates"]]


def order_terms(condition: str, base: dict, tokenizer, device: str) -> list[str]:
    terms = fused_terms(base["source_text_id"])
    if condition == "unranked":
        return terms
    elif condition == "wer":
        ranked = rank_by_asr_wer(terms, base["asr_transcript"])
        return [t.term for t in ranked]
    elif condition == "comet_delta":
        ranked = rank_by_comet_kiwi_delta(
            audio_path=base_audio_path(base["source_text_id"]),
            source_normalized=base["source_normalized"],
            baseline_mt_output=base["mt_output"],
            baseline_comet_kiwi=base["comet_kiwi"],
            candidate_terms=terms,
            tokenizer=tokenizer,
            device=device,
        )
        top_terms = [t.term for t in ranked]
        rest = [t for t in terms if t not in top_terms]
        return top_terms + rest
    raise ValueError(condition)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None, help="Cap sessions (comet_delta is expensive; use this to bound cost).")
    args = ap.parse_args()

    conditions = args.conditions.split(",")
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_log_dir = LOGS_ROOT / f"{'-'.join(conditions)}_{timestamp}"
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
    log(f"exp03 ranking: {len(baseline)} sessions, conditions={conditions}")

    from transformers import WhisperProcessor
    processor = WhisperProcessor.from_pretrained("openai/whisper-large-v3")

    term_translation_cache: dict[str, str] = {}

    def english_terms(spanish_terms: list[str]) -> list[str]:
        # See exp02_discovery_fusion/score.py for why this translation
        # step is needed: glossary terms are Spanish, TermAcc must be
        # checked in English.
        out = []
        for t in spanish_terms:
            if t not in term_translation_cache:
                term_translation_cache[t] = translate(t, device=args.device).strip().rstrip(".").lower()
            out.append(term_translation_cache[t])
        return out

    for condition in conditions:
        log(f"=== condition: {condition} ===")
        per_utterance = []
        t0 = time.time()

        for i, base in enumerate(baseline, 1):
            sid = base["source_text_id"]
            ordered = order_terms(condition, base, processor.tokenizer, args.device)
            prompt = build_prompt(ordered, processor.tokenizer)

            result = run_cascade(
                base_audio_path(sid),
                whisper_config=WhisperDecodeConfig(initial_prompt=prompt),
                device=args.device,
            )
            en_ordered = english_terms(ordered)
            ta = term_acc([base["reference_normalized"]], [result.mt_output], glossary=en_ordered)
            per_utterance.append({
                "source_text_id": sid, "mt_output": result.mt_output,
                "term_acc_score": ta.score, "term_hits": ta.hits, "term_total": ta.total,
            })
            if i % 10 == 0 or i == len(baseline):
                log(f"  [{i}/{len(baseline)}] {sid} termacc={ta.score:.3f}")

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
        elapsed = time.time() - t0

        log(f"  RESULT [{condition}]: TermAcc={corpus_term_acc:.4f} ({total_hits}/{total_terms}) "
            f"COMET-Kiwi={kiwi['system_score']:.4f} BLEU={bleu:.2f} chrF={chrf:.2f} "
            f"vs-baseline-delta={sig['delta']:.4f} p={sig['p_value']:.4f} [{elapsed:.0f}s]")

        out_path = RESULTS_DIR / f"{condition}_{timestamp}.json"
        out_path.write_text(json.dumps({
            "condition": condition, "n_sessions": len(baseline),
            "term_acc": corpus_term_acc, "term_hits": total_hits, "term_total": total_terms,
            "comet_kiwi": kiwi["system_score"], "bleu": bleu, "chrf": chrf,
            "vs_baseline_comet_kiwi": sig, "per_utterance": per_utterance,
        }, indent=2, ensure_ascii=False))
        log(f"  Written: {out_path}")

    (run_log_dir / "run.log").write_text("\n".join(log_lines) + "\n")
    return 0


_MANIFEST_CACHE: dict[str, str] | None = None


def base_audio_path(source_text_id: str) -> str:
    global _MANIFEST_CACHE
    if _MANIFEST_CACHE is None:
        pairs = [json.loads(l) for l in (REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl").open()]
        _MANIFEST_CACHE = {p["source_text_id"]: p["source_media_file"] for p in pairs}
    return _MANIFEST_CACHE[source_text_id]


if __name__ == "__main__":
    raise SystemExit(main())
