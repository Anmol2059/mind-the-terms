"""exp11 Stage C: score the full Graph-Routed MoE pipeline end to end.

Runs the complete architecture on all 126 sessions and produces the same
metric set every other injection condition in this thesis reports
(TermAcc, COMET-Kiwi, BLEU, chrF, paired-bootstrap significance against
the exp01 baseline, degenerate-repetition rate), so the numbers slot
directly into Chapter 7's comparison table.

Per session, the deployed pipeline is:
  1. one no-injection decode on the SAME backend the injected decode uses,
     giving this condition's own baseline transcript (see below)
  2. frozen-NLLB embeddings for the session's candidate terms
  3. term graph -> TextRank centrality + Zha mutual-reinforcement saliency
  4. one round-trip decode (EN->ES) -> per-term divergence
  5. the trained gate routes each term to LEAVE_ALONE / PROMPT / LOGIT
  6. ONE biased decode applying the whole routed plan (prompt-tier via
     `prompt_ids`, logit-tier via SequenceBiasLogitsProcessor, in the same
     `generate()` call -- see `methods/routing/moe_apply.py` for why this
     is not `dynamic_policy.apply_injection`), then translate, then score

Cost, and why this is the interesting part
--------------------------------------------
The existing dynamic policy (Ch.6 S6.3.2) decides its routing by MEASURING
each candidate's COMET-Kiwi delta at inference time -- roughly 6 extra
cascade decodes per session before it can inject anything. The gate
predicts the same decision from features that cost one round-trip decode
plus some CPU arithmetic. If the gate lands anywhere near the measured
policy's quality, the saving is most of the pipeline's per-session
inference cost, which matters directly for the real-time interpreting
setting this thesis targets. Wall-clock per session is recorded here for
exactly that comparison.

One backend for every session in this condition
------------------------------------------------
Every session is decoded through `methods/routing/moe_apply.py`
(`transformers`), including sessions where the gate routes every term to
LEAVE_ALONE -- those get an explicit no-injection decode rather than
reusing exp01's stored faster-whisper transcript. This costs one decode
on sessions that would otherwise be free, and it is worth it: mixing
backends across sessions inside a single reported condition means the
condition's corpus score is a blend of two decoders, and any difference
against another condition could come from the blend ratio rather than
from the method.

Worth recording, since it affects how exp11's numbers should be compared
to the rest of Chapter 7: the existing dynamic policy does NOT have this
property. `methods/injection/dynamic_policy.apply_injection` decodes via
faster-whisper when a session happens to have no logit-tier terms and via
`transformers` when it does, so the already-published dynamic-policy
conditions are per-session blends of both backends. That is not a claim
those results are wrong -- the effect is small and it is orthogonal to
what those experiments were testing -- but it does mean a small part of
any exp11-vs-dynamic-policy gap is attributable to decoder differences
rather than routing. Stated here rather than left for a reader to find.

Logit weight is fixed at the value the labels were measured at
--------------------------------------------------------------
Terms routed to LOGIT are biased at weight 1.5 -- the same weight Stage A
measured `delta_logit` at. Scaling the weight by the gate's confidence was
considered and rejected: it would deploy an action whose effect was never
measured, so the label would no longer describe what the system actually
does. Fixed weight keeps the deployed action identical to the measured one.
`MAX_LOGIT_WEIGHT` from `dynamic_policy.py` still applies as a hard clamp.

Whisper and NLLB are frozen. Only the gate was trained (Stage B).

Usage
-----
    python experiments/exp11_graph_moe/score_moe.py --device cuda:0 --limit 2   # smoke
    python experiments/exp11_graph_moe/score_moe.py --device cuda:0 --shard 0 --num-shards 2
"""

from __future__ import annotations

import argparse
import collections
import json
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from methods.cascade.nllb_mt import translate  # noqa: E402
from methods.embeddings.nllb_term_embeddings import embed_terms  # noqa: E402
from methods.graph.term_graph import build_term_graph, mutual_reinforcement, textrank_centrality  # noqa: E402
from methods.injection.dynamic_policy import InjectionPlan  # noqa: E402
from methods.routing.moe_apply import transcribe_with_plan  # noqa: E402
from methods.routing.moe_gate import Expert, MoEGate, features_from_record  # noqa: E402
from methods.routing.roundtrip import roundtrip, term_divergence, term_support  # noqa: E402

GLOSSARY_ROOT = REPO_ROOT / "data/glossaries/discovered"
SUGD_ROOT = GLOSSARY_ROOT / "sugd"
BASELINE_FILE = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
RESULTS_DIR = REPO_ROOT / "experiments/exp11_graph_moe/results"
LOGS_ROOT = REPO_ROOT / "results/logs/exp11_graph_moe"

LOGIT_WEIGHT = 1.5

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
    p = SUGD_ROOT / f"{sid}.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    return {c["word"]: {"entropy": c.get("entropy"), "disagreement": c.get("disagreement")}
            for c in d["candidates"]}


def load_gate(path: Path) -> MoEGate:
    with path.open("rb") as f:
        blob = pickle.load(f)
    return MoEGate(model=blob["model"], classes=[Expert(c) for c in blob["classes"]],
                   feature_names=blob["feature_names"])


def max_repeated_ngram(text: str, n: int = 3) -> int:
    """Same 3-gram degeneracy scan exp04 used, so the rates are comparable."""
    words = text.lower().split()
    if len(words) < n:
        return 0
    counts = collections.Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    return counts.most_common(1)[0][1] if counts else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--glossary", default="fused_sugd_llm")
    ap.add_argument("--top-n", type=int, default=6)
    ap.add_argument("--gate", type=Path, default=RESULTS_DIR / "gate_model.pkl")
    ap.add_argument("--logit-weight", type=float, default=LOGIT_WEIGHT)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.checkpoint is None:
        suffix = f"_shard{args.shard}of{args.num_shards}" if args.num_shards > 1 else ""
        args.checkpoint = RESULTS_DIR / f".checkpoint_moe_{args.glossary}{suffix}.json"

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_log_dir = LOGS_ROOT / f"score_moe_{timestamp}"
    run_log_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)
        (run_log_dir / "run.log").write_text("\n".join(log_lines) + "\n")

    if not args.gate.exists():
        log(f"No trained gate at {args.gate}. Run train_gate.py first.")
        return 1
    gate = load_gate(args.gate)
    log(f"Loaded gate: classes={[c.value for c in gate.classes]}")

    all_baseline = [json.loads(l) for l in BASELINE_FILE.open()]
    if args.limit:
        all_baseline = all_baseline[: args.limit]
    baseline = [b for i, b in enumerate(all_baseline) if i % args.num_shards == args.shard]
    log(f"exp11 Stage C: glossary={args.glossary} top_n={args.top_n} "
        f"shard {args.shard}/{args.num_shards}, {len(baseline)}/{len(all_baseline)} sessions")

    per_utterance: list[dict] = []
    done: set[str] = set()
    if args.checkpoint.exists():
        per_utterance = json.loads(args.checkpoint.read_text())
        done = {u["source_text_id"] for u in per_utterance}
        log(f"Resuming from {args.checkpoint}: {len(done)} sessions done")

    term_translation_cache: dict[str, str] = {}

    def english_terms(spanish: list[str]) -> list[str]:
        out = []
        for t in spanish:
            if t not in term_translation_cache:
                term_translation_cache[t] = translate(t, device=args.device).strip().rstrip(".").lower()
            out.append(term_translation_cache[t])
        return out

    from methods.eval.term_acc import term_acc

    t0 = time.time()
    n_this_run = 0
    for idx, base in enumerate(baseline, 1):
        sid = base["source_text_id"]
        if sid in done:
            continue
        t_sess = time.time()
        cands = glossary_terms(sid, args.glossary)
        all_terms = [t for t, _ in cands]
        terms = all_terms[: args.top_n]
        rrf = {t: s for t, s in cands}

        # Own-backend no-injection decode: the feature source AND the output
        # if the gate declines to inject anything (see module docstring).
        asr_baseline = transcribe_with_plan(
            audio_path(sid), prompt_terms=[], logit_terms=[], logit_weights=[],
            device=args.device,
        )
        mt_baseline = translate(asr_baseline, device=args.device)

        if not terms:
            plan = InjectionPlan(prompt_terms=[], logit_terms=[], logit_weights=[])
            routed = {}
        else:
            emb = embed_terms(terms, device=args.device)
            graph = build_term_graph(terms, emb, asr_baseline)
            central = textrank_centrality(graph.adjacency)
            mr_terms, _ = mutual_reinforcement(terms, asr_baseline)
            degree = graph.adjacency.sum(axis=1)
            rt = roundtrip(asr_baseline, mt_baseline, device=args.device)
            sugd = sugd_signals(sid)

            feats = np.stack([features_from_record({
                "rrf_score": rrf.get(t, 0.0), "rank": k,
                "centrality": float(central[k]), "mutual_reinforcement": float(mr_terms[k]),
                "graph_degree": float(degree[k]), "transcript_count": int(graph.counts[k]),
                "roundtrip_divergence": term_divergence(t, rt), "roundtrip_support": term_support(t, rt),
                "sugd_entropy": sugd.get(t, {}).get("entropy"),
                "sugd_disagreement": sugd.get(t, {}).get("disagreement"),
                "n_chars": len(t), "n_words": len(t.split()),
            }) for k, t in enumerate(terms)])

            choices = gate.predict(feats)
            routed = {t: c.value for t, c in zip(terms, choices)}
            prompt_terms = [t for t, c in zip(terms, choices) if c == Expert.PROMPT]
            logit_terms = [t for t, c in zip(terms, choices) if c == Expert.LOGIT]
            plan = InjectionPlan(prompt_terms=prompt_terms, logit_terms=logit_terms,
                                 logit_weights=[args.logit_weight] * len(logit_terms))

        if not plan.prompt_terms and not plan.logit_terms:
            # Gate chose LEAVE_ALONE for every term: this session's own
            # no-injection decode IS the system output, already computed
            # above on the same backend. No second decode needed.
            asr = asr_baseline
            mt_output = mt_baseline
        else:
            asr = transcribe_with_plan(
                audio_path(sid), prompt_terms=plan.prompt_terms,
                logit_terms=plan.logit_terms, logit_weights=plan.logit_weights,
                device=args.device,
            )
            mt_output = translate(asr, device=args.device)

        en_ordered = english_terms(all_terms)
        ta = term_acc([base["reference_normalized"]], [mt_output], glossary=en_ordered)
        per_utterance.append({
            "source_text_id": sid, "mt_output": mt_output,
            "routing": routed,
            "n_leave": sum(1 for v in routed.values() if v == Expert.LEAVE_ALONE.value),
            "n_prompt_tier": len(plan.prompt_terms), "n_logit_tier": len(plan.logit_terms),
            "term_acc_score": ta.score, "term_hits": ta.hits, "term_total": ta.total,
            "session_sec": time.time() - t_sess,
        })
        args.checkpoint.write_text(json.dumps(per_utterance, ensure_ascii=False))
        n_this_run += 1
        if idx % 5 == 0 or idx == len(baseline):
            log(f"  [{idx}/{len(baseline)}] {sid} termacc={ta.score:.3f} "
                f"leave={per_utterance[-1]['n_leave']} prompt={len(plan.prompt_terms)} "
                f"logit={len(plan.logit_terms)} "
                f"({(time.time()-t0)/max(n_this_run,1):.0f}s/session)")

    if args.num_shards > 1:
        log(f"Shard {args.shard}/{args.num_shards} complete: {len(per_utterance)} sessions -> {args.checkpoint}")
        return 0

    return finalize(per_utterance, baseline, args, timestamp, log)


def finalize(per_utterance, baseline, args, timestamp, log) -> int:
    from methods.eval.bleu_chrf import corpus_bleu, corpus_chrf
    from methods.eval.comet_kiwi import corpus_comet_kiwi
    from methods.eval.significance import paired_bootstrap_mean

    by_id = {u["source_text_id"]: u for u in per_utterance}
    ordered = [by_id[b["source_text_id"]] for b in baseline if b["source_text_id"] in by_id]
    base_ordered = [b for b in baseline if b["source_text_id"] in by_id]

    sources = [b["source_normalized"] for b in base_ordered]
    refs = [b["reference_normalized"] for b in base_ordered]
    hyps = [u["mt_output"] for u in ordered]

    kiwi = corpus_comet_kiwi(sources, hyps, normalize=False,
                             gpus=1 if args.device.startswith("cuda") else 0, device=args.device)
    bleu = corpus_bleu(refs, hyps, normalize=False)
    chrf = corpus_chrf(refs, hyps, normalize=False)
    hits = sum(u["term_hits"] for u in ordered)
    total = sum(u["term_total"] for u in ordered)
    ta = hits / total if total else 0.0
    sig = paired_bootstrap_mean(kiwi["segment_scores"], [b["comet_kiwi"] for b in base_ordered])

    degen = [u["source_text_id"] for u in ordered if max_repeated_ngram(u["mt_output"]) >= 10]
    clean = [u for u in ordered if u["source_text_id"] not in set(degen)]
    clean_refs = [b["reference_normalized"] for b in base_ordered if b["source_text_id"] not in set(degen)]
    clean_bleu = corpus_bleu(clean_refs, [u["mt_output"] for u in clean], normalize=False) if clean else 0.0

    n = len(ordered)
    routing_totals = {
        "leave_alone": sum(u["n_leave"] for u in ordered),
        "prompt": sum(u["n_prompt_tier"] for u in ordered),
        "logit": sum(u["n_logit_tier"] for u in ordered),
    }
    log(f"RESULT [exp11 graph-MoE glossary={args.glossary}]: TermAcc={ta:.4f} ({hits}/{total}) "
        f"COMET-Kiwi={kiwi['system_score']:.4f} BLEU={bleu:.2f} chrF={chrf:.2f} "
        f"delta={sig['delta']:+.4f} p={sig['p_value']:.4f} "
        f"degenerate={len(degen)}/{n} clean_BLEU={clean_bleu:.2f} routing={routing_totals} "
        f"mean_session_sec={np.mean([u['session_sec'] for u in ordered]):.1f}")

    out = RESULTS_DIR / f"moe_{args.glossary}_{timestamp}.json"
    out.write_text(json.dumps({
        "condition": "graph_moe", "glossary": args.glossary, "top_n": args.top_n,
        "logit_weight": args.logit_weight, "n_sessions": n,
        "term_acc": ta, "term_hits": hits, "term_total": total,
        "comet_kiwi": kiwi["system_score"], "bleu": bleu, "chrf": chrf,
        "vs_baseline_comet_kiwi": sig,
        "degenerate_sessions": degen, "clean_bleu": clean_bleu,
        "routing_totals": routing_totals,
        "mean_session_sec": float(np.mean([u["session_sec"] for u in ordered])),
        "per_utterance": ordered,
    }, indent=2, ensure_ascii=False))
    log(f"Written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
