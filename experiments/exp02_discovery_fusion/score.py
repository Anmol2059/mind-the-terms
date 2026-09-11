"""exp02_discovery_fusion: score each discovery condition (SUGD alone,
TF-IDF alone, LLM-proposal alone, fused) via injection, on all 126 pairs.

Design (thesis Ch.7 S7.2): "isolates the contribution of fusing three
discovery methods against each method used alone, holding the ranking
and injection stages fixed." Ranking is not yet finalized (`methods/ranking/`
built this session but tau/beta for the dynamic policy are still unset,
see docs/plan.md) — this script holds injection fixed at prompt-based
biasing applied uniformly to a condition's whole discovered glossary
(the "Prompt-only, fixed" arm from Ch.7's exp04 table), which isolates
discovery method as the only variable under test without waiting on the
still-open ranking-stage decisions.

Per-condition TermAcc uses that condition's OWN discovered glossary as
the term list (thesis Ch.3 S3.3.3's clarification: term source differs
by experiment), not a shared oracle list — this measures how well each
discovery method's own candidates are actually recovered once injected,
which is the comparison Ch.7's Table 7.2 (Candidate recall / TermAcc /
Composite) is built around. The exp01 baseline (no injection) is reused
from its saved results rather than recomputed.

Usage
-----
    python experiments/exp02_discovery_fusion/score.py --conditions sugd,tfidf
    python experiments/exp02_discovery_fusion/score.py --conditions llm_proposal,fused --device cuda:1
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

GLOSSARY_ROOT = REPO_ROOT / "data" / "glossaries" / "discovered"
RESULTS_DIR = REPO_ROOT / "experiments" / "exp02_discovery_fusion" / "results"
LOGS_ROOT = REPO_ROOT / "results" / "logs" / "exp02_discovery_fusion"
BASELINE_FILE = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"

CONDITIONS = ["sugd", "tfidf", "llm_proposal", "fused"]


def load_glossary_terms(condition: str, source_text_id: str) -> list[str]:
    path = GLOSSARY_ROOT / condition / f"{source_text_id}.json"
    d = json.loads(path.read_text())
    cands = d["candidates"]
    if condition == "sugd":
        return [c["word"] for c in cands]
    elif condition == "tfidf":
        return [c["term"] for c in cands]
    elif condition == "llm_proposal":
        return list(cands)
    elif condition in ("fused", "fused_sugd_tfidf", "fused_sugd_llm"):
        return [c["term"] for c in cands]
    raise ValueError(condition)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conditions", default=",".join(CONDITIONS), help="Comma-separated subset of: " + ",".join(CONDITIONS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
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
    log(f"exp02 scoring: {len(baseline)} sessions, conditions={conditions}")

    from transformers import WhisperProcessor
    processor = WhisperProcessor.from_pretrained("openai/whisper-large-v3")

    term_translation_cache: dict[str, str] = {}

    def english_terms(spanish_terms: list[str]) -> list[str]:
        # Glossary terms are Spanish (source-side, used to bias Whisper's
        # ASR); TermAcc must be checked against the English hypothesis and
        # reference, so terms need their own English rendering, not the
        # Spanish surface form. Cached globally since many terms repeat
        # across sessions/conditions (e.g. "señor", "presidente").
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
            terms = load_glossary_terms(condition, sid)
            prompt = build_prompt(terms, processor.tokenizer)
            result = run_cascade(
                base_audio_path(sid),
                whisper_config=WhisperDecodeConfig(initial_prompt=prompt),
                device=args.device,
            )

            en_terms = english_terms(terms)
            ta = term_acc([base["reference_normalized"]], [result.mt_output], glossary=en_terms)
            per_utterance.append({
                "source_text_id": sid,
                "mt_output": result.mt_output,
                "term_acc_score": ta.score,
                "term_hits": ta.hits,
                "term_total": ta.total,
                "n_terms": len(terms),
                "glossary_es": terms,
                "glossary_en": en_terms,
            })
            if i % 20 == 0 or i == len(baseline):
                log(f"  [{i}/{len(baseline)}] {sid} termacc={ta.score:.3f} ({ta.hits}/{ta.total})")

        sources = [b["source_normalized"] for b in baseline]
        hyps = [u["mt_output"] for u in per_utterance]
        refs = [b["reference_normalized"] for b in baseline]

        kiwi = corpus_comet_kiwi(sources, hyps, normalize=False, gpus=1 if args.device.startswith("cuda") else 0, device=args.device)
        bleu = corpus_bleu(refs, hyps, normalize=False)
        chrf = corpus_chrf(refs, hyps, normalize=False)

        total_hits = sum(u["term_hits"] for u in per_utterance)
        total_terms = sum(u["term_total"] for u in per_utterance)
        corpus_term_acc = total_hits / total_terms if total_terms else 0.0

        baseline_kiwi_scores = [b["comet_kiwi"] for b in baseline]
        sig = paired_bootstrap_mean(kiwi["segment_scores"], baseline_kiwi_scores)

        elapsed = time.time() - t0
        log(f"  RESULT [{condition}]: TermAcc={corpus_term_acc:.4f} ({total_hits}/{total_terms}) "
            f"COMET-Kiwi={kiwi['system_score']:.4f} BLEU={bleu:.2f} chrF={chrf:.2f} "
            f"vs-baseline-delta={sig['delta']:.4f} p={sig['p_value']:.4f} [{elapsed:.0f}s]")

        out_path = RESULTS_DIR / f"{condition}_{timestamp}.json"
        out_path.write_text(json.dumps({
            "condition": condition,
            "n_sessions": len(baseline),
            "term_acc": corpus_term_acc,
            "term_hits": total_hits,
            "term_total": total_terms,
            "comet_kiwi": kiwi["system_score"],
            "bleu": bleu,
            "chrf": chrf,
            "vs_baseline_comet_kiwi": sig,
            "per_utterance": per_utterance,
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
