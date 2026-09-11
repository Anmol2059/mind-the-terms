"""exp11 Stage A: measure a real per-term COMET-Kiwi delta FOR EACH EXPERT.

Why this run has to exist at all
---------------------------------
The Graph-MoE gate is the one trained component in this architecture, and
the plan for it assumed the labels already existed -- that the ranking
stage had been quietly accumulating (term -> measured downstream impact)
pairs across exp03/exp04c/exp07/exp08. **It has not.** Checked directly
before building anything: `methods/ranking/comet_kiwi_delta.py` computes
per-term deltas and returns them, but `exp03_ranking/run.py` only uses
them to reorder a prompt and then discards them, and
`exp04_injection_ablation/score_dynamic.py` persists only the aggregate
counts `n_prompt_tier`/`n_logit_tier` -- never a term string, never a
score. No result JSON in this repo contains a per-term label. So the
labels must be measured from scratch, and this script is that measurement.
It is also the first time this repo persists them, so every future
experiment gets them for free.

One delta per (term, expert), not one delta per term
-----------------------------------------------------
A gate that chooses between experts needs to know what each expert would
have *done*, so a single injection delta is not enough. Measured here:

  prompt-bias  -- delta from prompt-injecting this one term alone, via
                  Whisper's `prompt_ids`.
  logit-bias   -- delta from logit-biasing this one term alone at
                  weight=1.5.
  leave-alone  -- exactly 0.0 by construction (it IS the baseline), so it
                  costs no compute. This expert exists because of a real
                  finding: the fair baseline-vs-injected TermAcc
                  comparison showed the unmodified baseline sometimes
                  recovers a discovered term MORE often than the injected
                  system does (SUGD+LLM+dynamic: 0.8563 baseline vs.
                  0.8444 injected). Doing nothing is sometimes right, and
                  a gate cannot learn that unless it is an option.
  verify-first -- NOT separately decoded. It is defined as a conditional
                  policy over the two measured experts: escalate to
                  logit-bias if the round-trip check flags this term as
                  unsupported, otherwise leave alone. Its outcome is
                  therefore derivable from the measured deltas plus the
                  round-trip signal, at zero additional decode cost.

Every delta is measured against an OWN-BACKEND baseline
---------------------------------------------------------
Each session's deltas are taken against a no-injection decode produced by
the same `transformers` backend and the same code path as the two
injected arms -- NOT against exp01's stored baseline COMET-Kiwi. exp01's
baseline was decoded with faster-whisper/CTranslate2, and the two
backends do not produce byte-identical transcripts, so differencing
against it folds a constant per-session backend offset into every delta.

This was caught by the smoke test rather than reasoned about in advance,
and the symptom was diagnostic: on a short session where injection
provably changed nothing (all four decode paths returned an identical
transcript), all six terms still came back with an identical non-zero
delta of +0.00297 under both experts. That number was the backend
difference, not an injection effect -- and it would have made
`delta_leave_alone = 0.0` simply false, since leaving the term alone on
this backend also scores +0.00297 against exp01's baseline. Every label
would have been shifted by a session-specific constant, and the "all
terms in a session tied to one value" pattern would have looked like the
known short-audio scoring artifact instead of a measurement error.

With an own-backend baseline, leave-alone is 0.0 by construction and each
delta isolates the injection's effect. Cost: one extra decode per
session, on top of the twelve the two experts already need.

One ASR backend for everything, deliberately
---------------------------------------------
Both experts are measured through `methods/routing/moe_apply.py`, i.e. the
`transformers` Whisper backend, which is also what Stage C deploys. This
is a deliberate departure from `methods/ranking/comet_kiwi_delta.py`,
which measures prompt-injection deltas through `run_cascade` (the
faster-whisper/CTranslate2 backend) while logit biasing has only ever
existed on the `transformers` path. Mixing the two would mean the gate is
trained on labels from one decoder and evaluated on another, and any
routing preference it learned could be an artifact of the backend
difference rather than of the injection mechanism.

The cost of this choice is stated plainly: `delta_prompt` here is NOT
numerically comparable to exp03's ranking scores, because it comes from a
different decoder implementation. Internal consistency between label and
deployed action matters more for a trained router than comparability to
an earlier experiment, so the trade is made in that direction.

Why weight=1.5 for the logit expert
------------------------------------
It is exp04's own fixed-weight condition (thesis Ch.7 Table 7.4), so the
label is anchored to an already-characterised operating point rather than
a fresh guess, and it sits inside the 1.0-2.4 band the calibrated dynamic
policy actually produces. Note the biasing here is single-term: exp04's
13/126 degenerate-repetition rate came from applying 1.5 to ~17 terms at
once, a much more aggressive setting than one term alone.

Features are recorded alongside the labels
-------------------------------------------
Everything the gate could route on is computed and persisted in the same
record: frozen-NLLB embedding-graph centrality and mutual-reinforcement
saliency (`methods/graph/term_graph.py`), round-trip divergence
(`methods/routing/roundtrip.py`), SUGD's own entropy/disagreement where
the term came from SUGD, RRF fusion score, transcript frequency, and
surface form. Feature extraction is cheap and CPU-bound next to the
decodes, so it is done inline rather than as a second pass -- and it
means the labels ship with their features, which is what a future session
needs.

Whisper and NLLB are FROZEN throughout. This script measures; it trains
nothing.

Usage
-----
    python experiments/exp11_graph_moe/measure_expert_deltas.py --device cuda:0 --limit 2   # smoke
    python experiments/exp11_graph_moe/measure_expert_deltas.py --device cuda:0 --shard 0 --num-shards 2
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

import numpy as np  # noqa: E402

from methods.cascade.nllb_mt import translate  # noqa: E402
from methods.embeddings.nllb_term_embeddings import embed_terms  # noqa: E402
from methods.eval.comet_kiwi import corpus_comet_kiwi  # noqa: E402
from methods.graph.term_graph import build_term_graph, mutual_reinforcement, textrank_centrality  # noqa: E402
from methods.routing.moe_apply import transcribe_with_plan  # noqa: E402
from methods.routing.roundtrip import roundtrip, term_divergence, term_support  # noqa: E402

GLOSSARY_ROOT = REPO_ROOT / "data/glossaries/discovered"
SUGD_ROOT = GLOSSARY_ROOT / "sugd"
BASELINE_FILE = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
RESULTS_DIR = REPO_ROOT / "experiments/exp11_graph_moe/results"
LOGS_ROOT = REPO_ROOT / "results/logs/exp11_graph_moe"

LOGIT_LABEL_WEIGHT = 1.5  # see module docstring
DEFAULT_TOP_N = 6         # matches exp03/exp04's compute-budget scope

_MANIFEST: dict[str, str] | None = None


def audio_path(sid: str) -> str:
    global _MANIFEST
    if _MANIFEST is None:
        pairs = [json.loads(l) for l in (REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl").open()]
        _MANIFEST = {p["source_text_id"]: p["source_media_file"] for p in pairs}
    return _MANIFEST[sid]


def glossary_terms(sid: str, glossary: str) -> list[tuple[str, float]]:
    d = json.loads((GLOSSARY_ROOT / glossary / f"{sid}.json").read_text())
    key = "word" if glossary == "sugd" else "term"
    return [(c[key], float(c.get("score", 0.0))) for c in d["candidates"]]


def sugd_signals(sid: str) -> dict[str, dict]:
    """SUGD's own per-word entropy/disagreement, for terms that came from SUGD."""
    p = SUGD_ROOT / f"{sid}.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    return {c["word"]: {"entropy": c.get("entropy"), "disagreement": c.get("disagreement")}
            for c in d["candidates"]}


def kiwi_of(source_norm: str, hyp: str, device: str) -> float:
    return corpus_comet_kiwi(
        [source_norm], [hyp], normalize=False,
        gpus=1 if device.startswith("cuda") else 0, device=device,
    )["system_score"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--glossary", default="fused_sugd_llm",
                    help="Candidate source. Default fused_sugd_llm: the configuration with the "
                         "best COMET-Kiwi and least significant quality cost in the thesis (exp04c).")
    ap.add_argument("--top-n", type=int, default=DEFAULT_TOP_N)
    ap.add_argument("--logit-weight", type=float, default=LOGIT_LABEL_WEIGHT)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.checkpoint is None:
        suffix = f"_shard{args.shard}of{args.num_shards}" if args.num_shards > 1 else ""
        args.checkpoint = RESULTS_DIR / f".checkpoint_expert_deltas_{args.glossary}{suffix}.json"

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_log_dir = LOGS_ROOT / f"measure_{timestamp}"
    run_log_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)
        (run_log_dir / "run.log").write_text("\n".join(log_lines) + "\n")

    all_baseline = [json.loads(l) for l in BASELINE_FILE.open()]
    if args.limit:
        all_baseline = all_baseline[: args.limit]
    baseline = [b for i, b in enumerate(all_baseline) if i % args.num_shards == args.shard]
    log(f"exp11 Stage A: glossary={args.glossary} top_n={args.top_n} logit_w={args.logit_weight} "
        f"shard {args.shard}/{args.num_shards}, {len(baseline)}/{len(all_baseline)} sessions")

    records: list[dict] = []
    done: set[str] = set()
    if args.checkpoint.exists():
        records = json.loads(args.checkpoint.read_text())
        done = {r["source_text_id"] for r in records}
        log(f"Resuming from {args.checkpoint}: {len(done)} sessions already done")

    t0 = time.time()
    n_done_this_run = 0

    for idx, base in enumerate(baseline, 1):
        sid = base["source_text_id"]
        if sid in done:
            continue
        try:
            cands = glossary_terms(sid, args.glossary)
            terms = [t for t, _ in cands][: args.top_n]
            rrf = {t: s for t, s in cands}
            if not terms:
                records.append({"source_text_id": sid, "terms": [], "skipped": "empty glossary"})
                args.checkpoint.write_text(json.dumps(records, ensure_ascii=False))
                continue

            src = base["source_normalized"]

            # Own-backend, no-injection baseline (see module docstring).
            asr_baseline = transcribe_with_plan(
                audio_path(sid), prompt_terms=[], logit_terms=[], logit_weights=[],
                device=args.device,
            )
            mt_baseline = translate(asr_baseline, device=args.device)
            base_kiwi = kiwi_of(src, mt_baseline, args.device)

            # ---- session-level features (cheap, computed once) ----
            emb = embed_terms(terms, device=args.device)
            graph = build_term_graph(terms, emb, asr_baseline)
            central = textrank_centrality(graph.adjacency)
            mr_terms, _ = mutual_reinforcement(terms, asr_baseline)
            degree = graph.adjacency.sum(axis=1)
            rt = roundtrip(asr_baseline, mt_baseline, device=args.device)
            sugd = sugd_signals(sid)

            term_records = []
            for k, term in enumerate(terms):
                # ---- expert 1: prompt-bias this single term ----
                asr_p = transcribe_with_plan(
                    audio_path(sid), prompt_terms=[term], logit_terms=[], logit_weights=[],
                    device=args.device,
                )
                mt_p = translate(asr_p, device=args.device)
                delta_prompt = kiwi_of(src, mt_p, args.device) - base_kiwi

                # ---- expert 2: logit-bias this single term ----
                asr_l = transcribe_with_plan(
                    audio_path(sid), prompt_terms=[], logit_terms=[term],
                    logit_weights=[args.logit_weight], device=args.device,
                )
                mt_l = translate(asr_l, device=args.device)
                delta_logit = kiwi_of(src, mt_l, args.device) - base_kiwi

                term_records.append({
                    "term": term,
                    # ---- labels (leave_alone is 0.0 by construction) ----
                    "delta_prompt": float(delta_prompt),
                    "delta_logit": float(delta_logit),
                    "delta_leave_alone": 0.0,
                    # ---- routing features ----
                    "rrf_score": float(rrf.get(term, 0.0)),
                    "rank": k,
                    "centrality": float(central[k]) if k < len(central) else 0.0,
                    "mutual_reinforcement": float(mr_terms[k]) if k < len(mr_terms) else 0.0,
                    "graph_degree": float(degree[k]) if k < len(degree) else 0.0,
                    "transcript_count": int(graph.counts[k]) if k < len(graph.counts) else 0,
                    "roundtrip_divergence": float(term_divergence(term, rt)),
                    "roundtrip_support": int(term_support(term, rt)),
                    "sugd_entropy": sugd.get(term, {}).get("entropy"),
                    "sugd_disagreement": sugd.get(term, {}).get("disagreement"),
                    "n_chars": len(term),
                    "n_words": len(term.split()),
                    # ---- outputs, kept for later re-scoring without re-decoding ----
                    "mt_prompt": mt_p,
                    "mt_logit": mt_l,
                })

            records.append({
                "source_text_id": sid,
                "baseline_comet_kiwi": base_kiwi,
                "baseline_comet_kiwi_exp01": float(base["comet_kiwi"]),
                "baseline_backend": "transformers (own-backend, re-decoded)",
                "asr_baseline": asr_baseline,
                "mt_baseline": mt_baseline,
                "n_candidates_total": len(cands),
                "roundtrip_global_ratio": float(rt.global_ratio),
                "roundtrip_back_translation": rt.back_translation,
                "terms": term_records,
            })
            args.checkpoint.write_text(json.dumps(records, ensure_ascii=False))
            n_done_this_run += 1

            elapsed = time.time() - t0
            log(f"  [{idx}/{len(baseline)}] {sid} n_terms={len(term_records)} "
                f"dp_mean={np.mean([r['delta_prompt'] for r in term_records]):+.4f} "
                f"dl_mean={np.mean([r['delta_logit'] for r in term_records]):+.4f} "
                f"rt_ratio={rt.global_ratio:.3f} ({elapsed/max(n_done_this_run,1):.0f}s/session)")
        except Exception as e:  # noqa: BLE001 - one bad session must not kill a multi-hour run
            log(f"  [{idx}/{len(baseline)}] {sid} FAILED: {type(e).__name__}: {e}")
            raise

    out = RESULTS_DIR / f"expert_deltas_{args.glossary}_shard{args.shard}of{args.num_shards}_{timestamp}.json"
    out.write_text(json.dumps({
        "glossary": args.glossary, "top_n": args.top_n, "logit_weight": args.logit_weight,
        "shard": args.shard, "num_shards": args.num_shards,
        "n_sessions": len(records), "sessions": records,
    }, indent=2, ensure_ascii=False))
    log(f"Written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
