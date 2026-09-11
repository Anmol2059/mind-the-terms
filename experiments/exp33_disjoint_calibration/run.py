"""exp33: does the dynamic policy's calibration replicate on a genuinely
disjoint session split, and does the reported evaluation hold up once
scored only on sessions that provably were not used to derive it?

Motivation
----------
Chapter 6's tau=0.01, beta=100 calibration (score_dynamic.py) was measured
on a 26-session probe drawn from somewhere inside the same 126-session
evaluation subset every Chapter 7 table then reports results on -- which
26 sessions specifically was never saved to a reusable script or session
list anywhere in this repository, only described in prose. That means the
exact original calibration sessions cannot be identified and excluded
after the fact, and roughly one in five evaluation sessions plausibly
contributed to picking the exact threshold and weight the policy is later
scored with.

This experiment does not try to reconstruct the original 26 (impossible
without the missing session list). Instead it draws a NEW, independently
seeded 26-session calibration probe, stratified by duration the same way
the original was described, and asks two separate questions:

  1. Replication: does an independently drawn calibration probe land on
     a similar tau (~p90 of the measured delta distribution) to the
     original 0.01, or was the original threshold a property of that
     specific, unrecoverable 26-session draw?
  2. Held-out validity: scored ONLY on the 100 sessions NOT in this new
     draw -- a split verifiably disjoint from a real calibration probe,
     even though it cannot be proven disjoint from the untraceable
     original one -- does the already-reported dynamic-policy result
     (tau=0.01, beta=100, decoded once already, no new decode needed for
     this half) still hold?

Part 1 requires new GPU compute (the per-term COMET-Kiwi delta measurement
itself: two decodes' worth of signal per candidate term, ~2 x 6 x 26 =
312 scoring passes). Part 2 is pure re-aggregation of the already-decoded
dynamic_tau0.01_beta100.0_2026-08-24_02-28-51.json checkpoint and needs no
new decode at all.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from methods.ranking.comet_kiwi_delta import rank_by_comet_kiwi_delta  # noqa: E402

RESULTS_DIR = REPO_ROOT / "experiments/exp33_disjoint_calibration/results"
BASE01 = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
GLOSSARY_ROOT = REPO_ROOT / "data/glossaries/discovered/fused_sugd_llm"
DYNAMIC_RESULT = REPO_ROOT / "experiments/exp04_injection_ablation/results/dynamic_tau0.01_beta100.0_2026-08-24_02-28-51.json"
PAIRS = REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl"

TOP_N = 6
SEED = 20260904  # distinct, documented seed for THIS draw -- not a guess at the original


def load_base():
    out = {}
    for line in BASE01.open():
        if line.strip():
            d = json.loads(line)
            out[d["source_text_id"]] = d
    return out


def audio_by_sid():
    out = {}
    for line in PAIRS.open():
        if line.strip():
            d = json.loads(line)
            out[d["source_text_id"]] = d.get("source_media_file")
    return out


def stratified_draw(base: dict, n: int, seed: int) -> list[str]:
    """n sessions spread across the duration range, same stratification
    spirit as the original ('spanning the full 12-to-418-second range')."""
    sids = sorted(base, key=lambda s: base[s]["source_duration_sec"])
    rng = random.Random(seed)
    # 5 duration buckets, drawn from proportionally
    k = 5
    buckets = [sids[i::k] for i in range(k)]
    per_bucket = n // k
    remainder = n - per_bucket * k
    chosen = []
    for i, b in enumerate(buckets):
        take = per_bucket + (1 if i < remainder else 0)
        chosen.extend(rng.sample(b, min(take, len(b))))
    return chosen


def glossary_terms(sid: str, k: int = TOP_N) -> list[str]:
    f = GLOSSARY_ROOT / f"{sid}.json"
    if not f.exists():
        return []
    return [c["term"] for c in json.loads(f.read_text()).get("candidates", [])[:k]]


def percentile(values: list[float], p: float) -> float:
    s = sorted(values)
    if not s:
        return 0.0
    idx = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return s[idx]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-sessions", type=int, default=26)
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = args.checkpoint or (RESULTS_DIR / f".checkpoint_probe_seed{SEED}.json")

    base = load_base()
    audio = audio_by_sid()
    calib_sids = stratified_draw(base, args.n_sessions, SEED)
    print(f"exp33: {len(calib_sids)} NEW calibration sessions drawn (seed={SEED}), "
          f"disjoint by construction from the {126 - len(calib_sids)} left over", flush=True)
    print("calibration session IDs:", calib_sids, flush=True)

    from transformers import WhisperProcessor
    processor = WhisperProcessor.from_pretrained("openai/whisper-large-v3")
    tokenizer = processor.tokenizer

    records, done = [], set()
    if ckpt.exists():
        records = json.loads(ckpt.read_text())
        done = {r["source_text_id"] for r in records}
        print(f"resuming: {len(done)} sessions done", flush=True)

    t0 = time.time()
    for i, sid in enumerate(calib_sids, 1):
        if sid in done or sid not in audio:
            continue
        b = base[sid]
        terms = glossary_terms(sid)
        if not terms:
            records.append({"source_text_id": sid, "deltas": []})
            continue
        try:
            ranked = rank_by_comet_kiwi_delta(
                audio_path=audio[sid],
                source_normalized=b["source_normalized"],
                baseline_mt_output=b["mt_output"],
                baseline_comet_kiwi=b["comet_kiwi"],
                candidate_terms=terms,
                tokenizer=tokenizer,
                device=args.device,
                top_n=TOP_N,
            )
        except Exception as e:
            print(f"  ! {sid}: {e}", flush=True)
            continue
        records.append({"source_text_id": sid,
                        "deltas": [{"term": t.term, "score": t.score} for t in ranked]})
        ckpt.write_text(json.dumps(records))
        print(f"  {i}/{len(calib_sids)}  {(time.time()-t0)/60:.1f} min", flush=True)

    all_deltas = [d["score"] for r in records for d in r["deltas"]]
    p90 = percentile(all_deltas, 0.90)
    p95 = percentile(all_deltas, 0.95)
    print(f"\nn terms measured: {len(all_deltas)}", flush=True)
    print(f"p90={p90:.4f}  p95={p95:.4f}  (original calibration: tau=0.01 ~ p90=0.0103)", flush=True)

    # --- Part 2: held-out re-aggregation of the already-decoded dynamic-policy result ---
    # No new decode: dynamic_tau0.01_beta100.0_2026-08-24_02-28-51.json already covers
    # all 126 sessions; this just restricts the aggregate to the ones NOT in this
    # session's fresh calibration draw, a split verifiably disjoint from a real
    # calibration probe. This is the UNGROUNDED TermAcc basis (matching the raw
    # term_hits/term_total this checkpoint stores); the exp22 grounded-correction
    # pass would need per-term grounding data not present in this per-session file,
    # so this held-out figure should be read on the same ungrounded basis as the
    # 0.8087 corpus-wide figure this same checkpoint produces, not the 0.7810
    # grounded-corrected number Chapter 7 reports as final.
    dyn = json.loads(DYNAMIC_RESULT.read_text())
    per_all = {r["source_text_id"]: r for r in dyn["per_utterance"]}
    held_out_sids = [s for s in base if s not in calib_sids and s in per_all]

    full_hits = sum(per_all[s]["term_hits"] for s in per_all)
    full_total = sum(per_all[s]["term_total"] for s in per_all)
    ho_hits = sum(per_all[s]["term_hits"] for s in held_out_sids)
    ho_total = sum(per_all[s]["term_total"] for s in held_out_sids)

    print(f"\nFull 126-session (ungrounded) TermAcc: {full_hits/full_total:.4f} ({full_hits}/{full_total})", flush=True)
    print(f"Held-out {len(held_out_sids)}-session (ungrounded) TermAcc: "
          f"{ho_hits/ho_total:.4f} ({ho_hits}/{ho_total})", flush=True)

    out = {
        "seed": SEED, "n_calib_sessions": len(calib_sids), "calib_session_ids": calib_sids,
        "n_terms_measured": len(all_deltas), "p90": p90, "p95": p95,
        "original_tau": 0.01, "original_p90": 0.0103,
        "n_held_out_sessions": len(held_out_sids),
        "full_126_termacc_ungrounded": full_hits / full_total if full_total else None,
        "held_out_termacc_ungrounded": ho_hits / ho_total if ho_total else None,
        "held_out_hits": ho_hits, "held_out_total": ho_total,
    }
    f = RESULTS_DIR / f"disjoint_calibration_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {f.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
