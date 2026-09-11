"""exp04_injection_ablation: the DYNAMIC, confidence-gated policy row of
thesis Ch.7 Table 7.4 (Ch.6 S6.3.2) — the actual proposed contribution,
compared against the two fixed-mechanism rows already scored
(`score.py`: prompt-only, logit-only uniform weight=1.5).

Per session: rank the fused glossary's top-N candidates by real, measured
per-term COMET-Kiwi delta (`methods/ranking/comet_kiwi_delta.py`, same
top_n=6/session compute-budget scope already used in exp03 — this is the
expensive part, ~1500 extra cascade runs), then route each ranked term to
prompt-based or logit-based biasing via `methods/injection/dynamic_policy.py`
using tau/beta (see CALIBRATION note below). Terms beyond the ranked
top-N (no measured S_i) default to the prompt tier — a deliberately safe
choice: without evidence a term deserves forceful logit biasing, it
should not get it.

CALIBRATION (tau, beta) — chosen 2026-08-23, not yet author-confirmed
-----------------------------------------------------------------------
No prior run had ever saved raw per-term COMET-Kiwi deltas (exp03's
comet_delta condition only used them to reorder a prompt, then discarded
them). A 3-session calibration probe (this session, see
main_prompt.md/docs/plan.md) measured real S_i values before picking
tau/beta rather than guessing blind. Also found and fixed a real bug
while calibrating: `methods/ranking/comet_kiwi_delta.py` checked
`device == "cuda"` exactly, so passing `"cuda:1"` (this repo's normal
device string) silently fell back to CPU for COMET scoring — already
true of the completed exp03 comet_delta run too (valid, just slower than
it should have been). Fixed to `device.startswith("cuda")`.

SUPERSEDED first attempt (tau=0.0, beta=500, based on only 18 terms from
3 sessions): correctly challenged by the user as too small a sample to
trust for a 126-session run. Replaced with a proper calibration: 156
terms from 26 sessions, stratified across the full 12s-418s duration
range (not just 3 short early sessions).

Real distribution: roughly symmetric (44.2% positive, 51.3% negative,
median ~0), but with a heavy tail caused by a real, separate finding —
3 of the 26 sessions showed every one of their candidate terms tied to
the EXACT same delta value (e.g. all 5 terms in one session at -0.36136).
This means the whole-session COMET-Kiwi score itself swung when ANY term
was injected (short-audio decoding instability), not that those specific
terms were individually good or bad — a real methodological caveat in
this per-term measurement procedure, not a bug, and not fixed here.
Excluding those 3 artifact sessions (138 clean terms), percentiles barely
moved (p90/p95 identical, only the extreme tail shrank), confirming p90/p95
are stable choices unaffected by the artifact:
  p50=0.000, p75=0.0015, p90=0.0103, p95=0.0242, p99=0.033 (clean subset)

tau = 0.01 (~p90 of the clean distribution): routes only the top ~10% of
terms, genuine above-median measured benefit, to forceful logit biasing;
everything else (all negative, zero, and small-positive terms) gets
gentle prompt-based biasing. Deliberately selective — NOT tau=0, which
would have routed ~44% of terms to the aggressive tier.
beta = 100: maps a typical selected term (delta ~0.01-0.024) to weight
~1.0-2.4, the same order exp04's own flat-weight run showed is usable
(not risk-free). The MAX_LOGIT_WEIGHT=2.5 clamp (see dynamic_policy.py,
added this session for exactly this reason) catches the session-level
artifact outliers found here, which would otherwise map to weight ~30+
uncapped.

This is a defensible calibration against real, measured data, following
the same pattern already used for exp04's fixed-weight condition
(weight=1.5, "chosen from the direct weight-sweep evidence") and SUGD's
hyperparameters (5 samples, temp 0.7) — not a final author-confirmed
value. Flag for author review before treating this row as thesis-final.

Usage
-----
    python experiments/exp04_injection_ablation/score_dynamic.py --device cuda:1
    python experiments/exp04_injection_ablation/score_dynamic.py --device cuda:1 --limit 5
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
from methods.injection.dynamic_policy import RankedTerm, apply_injection, plan_injection  # noqa: E402
from methods.ranking.comet_kiwi_delta import rank_by_comet_kiwi_delta  # noqa: E402

GLOSSARY_ROOTS = {
    "fused": REPO_ROOT / "data/glossaries/discovered/fused",
    "sugd": REPO_ROOT / "data/glossaries/discovered/sugd",
    "fused_sugd_llm": REPO_ROOT / "data/glossaries/discovered/fused_sugd_llm",
    "ragm": REPO_ROOT / "data/glossaries/discovered/ragm",
    "fused_sugd_llm_roundtrip": REPO_ROOT / "data/glossaries/discovered/fused_sugd_llm_roundtrip",
    "fused_sugd_gemini": REPO_ROOT / "data/glossaries/discovered/fused_sugd_gemini",
    "fused_sugd_claude": REPO_ROOT / "data/glossaries/discovered/fused_sugd_claude",
}
GLOSSARY_KEYS = {
    "fused": "term", "sugd": "word", "fused_sugd_llm": "term", "ragm": "term",
    "fused_sugd_llm_roundtrip": "term",
    "fused_sugd_gemini": "term", "fused_sugd_claude": "term",
}
BASELINE_FILE = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
RESULTS_DIR = REPO_ROOT / "experiments/exp04_injection_ablation/results"
LOGS_ROOT = REPO_ROOT / "results/logs/exp04_injection_ablation"

TAU = 0.01   # see module docstring for calibration reasoning; override with --tau
BETA = 100.0  # see module docstring for calibration reasoning; override with --beta
UNMEASURED_SCORE = -1.0  # sentinel: terms beyond the ranked top-N, always <= tau -> prompt tier

_MANIFEST_CACHE: dict[str, str] | None = None


def audio_path(source_text_id: str) -> str:
    global _MANIFEST_CACHE
    if _MANIFEST_CACHE is None:
        pairs = [json.loads(l) for l in (REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl").open()]
        _MANIFEST_CACHE = {p["source_text_id"]: p["source_media_file"] for p in pairs}
    return _MANIFEST_CACHE[source_text_id]


def glossary_terms(source_text_id: str, glossary: str) -> list[str]:
    d = json.loads((GLOSSARY_ROOTS[glossary] / f"{source_text_id}.json").read_text())
    key = GLOSSARY_KEYS[glossary]
    return [c[key] for c in d["candidates"]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tau", type=float, default=TAU)
    ap.add_argument("--beta", type=float, default=BETA)
    ap.add_argument("--top-n", type=int, default=6, help="Candidates/session scored for real S_i (compute-budget scope, matches exp03).")
    ap.add_argument("--glossary", choices=["fused", "sugd", "fused_sugd_llm", "ragm", "fused_sugd_llm_roundtrip", "fused_sugd_gemini", "fused_sugd_claude"], default="fused",
                     help="Which discovery method's glossary to inject. 'sugd' answers the question of "
                          "whether SUGD alone still beats the fused glossary once BOTH get the same "
                          "ranking+dynamic-injection treatment (exp02 only compared them under prompt-only).")
    ap.add_argument("--shard", type=int, default=0, help="This process's shard index (0-based), for splitting across GPUs.")
    ap.add_argument("--num-shards", type=int, default=1, help="Total parallel shards. >1 skips corpus-level aggregation (each shard only has a subset).")
    ap.add_argument("--checkpoint", type=Path, default=None,
                     help="Path to a per-session checkpoint file (JSON list of per_utterance records). "
                          "If it exists, already-completed sessions are skipped and resumed from; written "
                          "to after every session so a crash (e.g. another process's GPU OOM) loses at most "
                          "one in-flight session, not the whole run.")
    args = ap.parse_args()

    if args.checkpoint is None:
        shard_suffix = f"_shard{args.shard}of{args.num_shards}" if args.num_shards > 1 else ""
        args.checkpoint = RESULTS_DIR / f".checkpoint_dynamic_{args.glossary}_tau{args.tau}_beta{args.beta}{shard_suffix}.json"

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_log_dir = LOGS_ROOT / f"dynamic_{args.glossary}_{timestamp}"
    run_log_dir.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    all_baseline = [json.loads(l) for l in BASELINE_FILE.open()]
    if args.limit:
        all_baseline = all_baseline[: args.limit]
    baseline = [b for i, b in enumerate(all_baseline) if i % args.num_shards == args.shard]
    log(f"exp04 dynamic policy (glossary={args.glossary}, tau={args.tau}, beta={args.beta}, top_n={args.top_n}): "
        f"shard {args.shard}/{args.num_shards}, {len(baseline)}/{len(all_baseline)} sessions")

    from transformers import WhisperProcessor
    processor = WhisperProcessor.from_pretrained("openai/whisper-large-v3")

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
    n_prompt_tier_total = sum(u["n_prompt_tier"] for u in per_utterance)
    n_logit_tier_total = sum(u["n_logit_tier"] for u in per_utterance)

    for i, base in enumerate(baseline, 1):
        sid = base["source_text_id"]
        if sid in done_sids:
            continue
        terms = glossary_terms(sid, args.glossary)

        ranked = rank_by_comet_kiwi_delta(
            audio_path=audio_path(sid), source_normalized=base["source_normalized"],
            baseline_mt_output=base["mt_output"], baseline_comet_kiwi=base["comet_kiwi"],
            candidate_terms=terms, tokenizer=processor.tokenizer, device=args.device, top_n=args.top_n,
        )
        measured_terms = {r.term for r in ranked}
        ranked_terms = [RankedTerm(term=r.term, score=r.score) for r in ranked]
        ranked_terms += [RankedTerm(term=t, score=UNMEASURED_SCORE) for t in terms if t not in measured_terms]

        plan = plan_injection(ranked_terms, tau=args.tau, beta=args.beta)
        n_prompt_tier_total += len(plan.prompt_terms)
        n_logit_tier_total += len(plan.logit_terms)

        asr_transcript = apply_injection(audio_path(sid), plan, device=args.device)
        mt_output = translate(asr_transcript, device=args.device)

        en_ordered = english_terms(terms)
        ta = term_acc([base["reference_normalized"]], [mt_output], glossary=en_ordered)
        per_utterance.append({
            "source_text_id": sid, "mt_output": mt_output,
            "n_prompt_tier": len(plan.prompt_terms), "n_logit_tier": len(plan.logit_terms),
            "term_acc_score": ta.score, "term_hits": ta.hits, "term_total": ta.total,
        })
        args.checkpoint.write_text(json.dumps(per_utterance, ensure_ascii=False))
        if i % 5 == 0 or i == len(baseline):
            elapsed = time.time() - t0
            log(f"  [{i}/{len(baseline)}] {sid} termacc={ta.score:.3f} "
                f"prompt_tier={len(plan.prompt_terms)} logit_tier={len(plan.logit_terms)} "
                f"({elapsed/i:.1f}s/session avg)")

    if args.num_shards > 1:
        log(f"Shard {args.shard}/{args.num_shards} complete: {len(baseline)} sessions written to {args.checkpoint}. "
            f"Run --num-shards 1 with a combined checkpoint (or the finalize step) to score the full corpus.")
        (run_log_dir / "run.log").write_text("\n".join(log_lines) + "\n")
        return 0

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

    log(f"RESULT [dynamic glossary={args.glossary} tau={args.tau} beta={args.beta}]: TermAcc={corpus_term_acc:.4f} "
        f"({total_hits}/{total_terms}) COMET-Kiwi={kiwi['system_score']:.4f} BLEU={bleu:.2f} chrF={chrf:.2f} "
        f"vs-baseline-delta={sig['delta']:.4f} p={sig['p_value']:.4f} "
        f"avg_prompt_tier={n_prompt_tier_total/len(baseline):.1f} avg_logit_tier={n_logit_tier_total/len(baseline):.1f} "
        f"[{elapsed:.0f}s]")

    out_path = RESULTS_DIR / f"dynamic_{args.glossary}_tau{args.tau}_beta{args.beta}_{timestamp}.json"
    out_path.write_text(json.dumps({
        "condition": "dynamic", "glossary": args.glossary, "tau": args.tau, "beta": args.beta, "top_n": args.top_n,
        "n_sessions": len(baseline),
        "term_acc": corpus_term_acc, "term_hits": total_hits, "term_total": total_terms,
        "comet_kiwi": kiwi["system_score"], "bleu": bleu, "chrf": chrf,
        "vs_baseline_comet_kiwi": sig,
        "avg_prompt_tier": n_prompt_tier_total / len(baseline),
        "avg_logit_tier": n_logit_tier_total / len(baseline),
        "per_utterance": per_utterance,
    }, indent=2, ensure_ascii=False))
    log(f"Written: {out_path}")

    (run_log_dir / "run.log").write_text("\n".join(log_lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
