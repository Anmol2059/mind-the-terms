"""exp27, Component A: utility-ranked glossary candidate selection.

U(t, s) = D(t, s) * R(t, s) * C(t, s)

Replaces exp26's "rank word types by max ASR uncertainty within session" with
a three-factor score, following the brief this experiment is testing. The
brief's own numbered facts, all independently verified against this repo's
real results before this script was written, are the reason each factor
exists:

  D -- error likelihood. exp26's own out-of-fold type-level detector, reused
       unchanged (data/glossaries/discovered/exp26_whisper-large-v3/*.json).
       exp26 established this alone gets AUC 0.9125 but only 0.396 precision
       at identifying words actually WORTH injecting -- it is necessary, not
       sufficient.

  R -- domain relevance. Leave-one-out inverse document frequency computed
       WITHIN the type's EPIC event (23 distinct events across 126 sessions),
       plus a hard drop for any type in more than 5% of ALL 126 sessions
       regardless of event. This is what is meant to suppress the boilerplate
       exp26 found (gracias top-ranked in 44/126 sessions, senor in 37,
       presidente in 28) while keeping genuine event-specific terminology.

  C -- counterfactual injection utility, THE NEW PART. For each surviving
       candidate, decode the chunk containing its highest-uncertainty
       occurrence once with that single term supplied as a prompt hint
       (methods.injection.scored_decode, itself built from two already-
       tested code paths, not new decode machinery), and once without any
       hint. C = max(0, P_biased(word) - P_unbiased(word)) at that word's
       position. If the model already produces the word confidently without
       help, biasing barely moves its probability and C is near zero: this
       is a direct, mechanistic answer to Fact 4 (Whisper is already correct
       on 95.7% of the existing pipeline's candidates before any injection),
       computed per-candidate rather than assumed from an aggregate figure.

Output: one glossary file per session, in the exact oracle-glossary JSON
format (`source_text_id`, `candidates: [{term, score}]`) so it drops straight
into `experiments/exp23_weak_asr_headroom/run.py` unchanged.

GPU-bound (Component C's decodes); everything else is CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments/exp18_word_error_detection"))

MODEL_TO_DISPLAY = {"openai/whisper-small": "whisper-small",
                    "openai/whisper-large-v3": "whisper-large-v3"}


def d_glossary_dir(model: str) -> Path:
    return REPO_ROOT / f"data/glossaries/discovered/exp26_{MODEL_TO_DISPLAY[model]}"


def out_dir(model: str) -> Path:
    return REPO_ROOT / f"data/glossaries/discovered/exp27_utility_gated_{MODEL_TO_DISPLAY[model]}"
LOG_DIR = REPO_ROOT / "experiments/exp27_utility_gated_selection/results"
GLOBAL_DF_DROP = 0.05
D_TOP_N = 15           # candidates per session carried into the R/C stage
FINAL_TOP_K = 25        # candidates written per session (exp23 slices per budget)


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.casefold())
    return "".join(c for c in s if unicodedata.category(c) != "Mn").strip(".,;:!?¿¡\"'()")


def load_event_map() -> dict[str, str]:
    """session_id -> event_id, from the oracle glossary files (already carry it)."""
    m = {}
    for f in (REPO_ROOT / "data/glossaries/discovered/oracle_large_errors").glob("*.json"):
        d = json.loads(f.read_text())
        m[d["source_text_id"]] = d.get("event_id", d["source_text_id"])
    return m


def load_d_candidates(model: str) -> dict[str, list[dict]]:
    """session_id -> D-ranked candidates (term, score), exp26's own output, unchanged."""
    out = {}
    for f in d_glossary_dir(model).glob("*.json"):
        d = json.loads(f.read_text())
        out[d["source_text_id"]] = d["candidates"]
    return out


def compute_r_scores(d_cands: dict[str, list[dict]], event_map: dict[str, str]) -> dict[str, dict[str, float]]:
    """session_id -> {normalized_type: R score}, plus the global >5% hard drop.

    R(t,s) = 1 - (sessions_in_event_containing_t - 1) / (sessions_in_event - 1),
    leave-one-out within the type's EPIC event. Types with only one session in
    their event get R=1 (no other session to compare against -- cannot be
    boilerplate by construction, since there's nothing to be common across).
    """
    sessions_by_event: dict[str, list[str]] = defaultdict(list)
    for sid, ev in event_map.items():
        sessions_by_event[ev].append(sid)

    global_doc_freq = Counter()
    for sid, cands in d_cands.items():
        types_here = {_norm(c["term"]) for c in cands}
        for t in types_here:
            global_doc_freq[t] += 1
    n_sessions = len(d_cands)

    out: dict[str, dict[str, float]] = {}
    for sid, cands in d_cands.items():
        ev = event_map.get(sid, sid)
        ev_sessions = sessions_by_event[ev]
        n_ev = len(ev_sessions)
        ev_doc_freq = Counter()
        for other in ev_sessions:
            for c in d_cands.get(other, []):
                ev_doc_freq[_norm(c["term"])] += 1

        scores = {}
        for c in cands:
            t = _norm(c["term"])
            if global_doc_freq[t] / n_sessions > GLOBAL_DF_DROP:
                scores[t] = 0.0  # hard drop, boilerplate
                continue
            if n_ev <= 1:
                scores[t] = 1.0
            else:
                df_here = ev_doc_freq[t]
                scores[t] = 1.0 - (df_here - 1) / (n_ev - 1)
        out[sid] = scores
    return out


def chunk_audio(audio, chunk_sec: int):
    n = chunk_sec * 16000
    return [audio[i:i + n] for i in range(0, len(audio), n)] or [audio]


def unbiased_words_by_chunk(audio, model_name: str, device: str, chunk_sec: int) -> list[list[tuple[str, float]]]:
    """Unbiased (word, probability) list PER CHUNK, decoded once per session
    and shared across every candidate's C computation. EPIC sessions run up
    to several hundred seconds, well past one 30s chunk (chapter7 cites
    700+ second speeches), so a candidate's occurrence has to be located
    across the whole session, not assumed to be in the first chunk."""
    from methods.injection.scored_decode import transcribe_chunk_with_prompt_scored
    return [transcribe_chunk_with_prompt_scored(c, [], model_name, device=device)
            for c in chunk_audio(audio, chunk_sec)]


def compute_c_score(term: str, audio, chunks, unbiased_by_chunk: list[list[tuple[str, float]]],
                    model_name: str, device: str) -> tuple[float, dict]:
    """Counterfactual utility for one candidate, located in whichever chunk
    the unbiased decode actually contains it (or, if it appears nowhere
    unbiased, chunk 0 as the point of comparison for the "forced from
    nothing" case). Only the biased half is decoded fresh per candidate;
    the unbiased half is computed once per session and passed in shared."""
    from methods.injection.scored_decode import transcribe_chunk_with_prompt_scored

    nt = _norm(term)
    chunk_idx, p_unbiased = None, None
    for i, words in enumerate(unbiased_by_chunk):
        p = max((p for w, p in words if _norm(w) == nt), default=None)
        if p is not None:
            chunk_idx, p_unbiased = i, p
            break

    target_chunk = chunks[chunk_idx] if chunk_idx is not None else chunks[0]
    biased = transcribe_chunk_with_prompt_scored(target_chunk, [term], model_name, device=device)
    p_biased = max((p for w, p in biased if _norm(w) == nt), default=None)

    if p_biased is None:
        return 0.0, {"reason": "term_not_in_biased_output_either", "chunk": chunk_idx}
    if p_unbiased is None:
        return max(0.0, p_biased), {"p_biased": p_biased, "p_unbiased": 0.0,
                                    "reason": "not_found_unbiased_in_any_chunk", "chunk": 0}
    return max(0.0, p_biased - p_unbiased), {"p_biased": p_biased, "p_unbiased": p_unbiased,
                                             "chunk": chunk_idx}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--model", required=True, choices=sorted(MODEL_TO_DISPLAY))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args()

    from extract_signals import audio_path as get_audio_path
    from methods.injection.scored_decode import _load_audio, CHUNK_SEC

    event_map = load_event_map()
    d_cands = load_d_candidates(args.model)
    if not d_cands:
        print(f"No exp26 glossary found at {d_glossary_dir(args.model)} -- "
              f"run exp26's build_glossary.py for this model first.")
        return 1
    r_scores = compute_r_scores(d_cands, event_map)

    OUT_DIR = out_dir(args.model)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    disp = MODEL_TO_DISPLAY[args.model]
    ckpt_path = args.checkpoint or LOG_DIR / f".checkpoint_utility_{disp}_shard{args.shard}of{args.num_shards}.json"
    done: dict[str, dict] = json.loads(ckpt_path.read_text()) if ckpt_path.exists() else {}

    sids = sorted(d_cands)
    sids = [s for i, s in enumerate(sids) if i % args.num_shards == args.shard]
    print(f"shard {args.shard}/{args.num_shards}: {len(sids)} sessions, {len(done)} already done")

    t0 = time.time()
    for i, sid in enumerate(sids, 1):
        if sid in done:
            continue
        cands = d_cands[sid]
        r = r_scores[sid]

        # rank by D * R, keep the top D_TOP_N survivors (R=0 boilerplate is
        # dropped here, before any GPU work is spent on it)
        scored = [(c["term"], c["score"], r.get(_norm(c["term"]), 0.0)) for c in cands]
        scored = [(t, d, rr) for t, d, rr in scored if rr > 0]
        scored.sort(key=lambda x: -(x[1] * x[2]))
        survivors = scored[:D_TOP_N]

        if not survivors:
            done[sid] = {"source_text_id": sid, "candidates": [], "debug": []}
            continue

        audio = _load_audio(get_audio_path(sid))
        chunks = chunk_audio(audio, CHUNK_SEC)
        unbiased_by_chunk = unbiased_words_by_chunk(audio, args.model, args.device, CHUNK_SEC)

        rows = []
        for term, d_score, r_score in survivors:
            c_score, dbg = compute_c_score(term, audio, chunks, unbiased_by_chunk,
                                           args.model, args.device)
            u = d_score * r_score * c_score
            rows.append({"term": term, "D": d_score, "R": r_score, "C": c_score,
                        "U": u, "debug": dbg})

        rows.sort(key=lambda x: -x["U"])
        final = [r for r in rows if r["U"] > 0][:FINAL_TOP_K]

        done[sid] = {
            "source_text_id": sid,
            "candidates": [{"term": r["term"], "score": r["U"]} for r in final],
            "debug": rows,  # full D/R/C breakdown, all survivors, per logging requirement
        }
        ckpt_path.write_text(json.dumps(done, ensure_ascii=False))

        if i % 5 == 0 or i == len(sids):
            print(f"  [{i}/{len(sids)}] {sid}  survivors={len(survivors)}  "
                  f"kept={len(final)}  ({(time.time()-t0)/i:.1f}s/session)", flush=True)

    for sid, rec in done.items():
        out = {"source_text_id": sid, "candidates": rec["candidates"]}
        (out_dir(args.model) / f"{sid}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
        (LOG_DIR / f"debug_{disp}_{sid}.json").write_text(
            json.dumps({"source_text_id": sid, "rows": rec["debug"]}, indent=1, ensure_ascii=False))

    print(f"Written {len(done)} glossary files to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
