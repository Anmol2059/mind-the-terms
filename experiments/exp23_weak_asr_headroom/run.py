"""exp23: can glossary injection help AT ALL on a weak ASR model, and is
prompt-crowding the reason it previously hurt?

The gating question
--------------------
Two measurements box injection in:
  * exp12: on `whisper-large-v3`, baseline ASR is already 92-99% correct on
    the terms discovery proposes. Injection has almost no headroom, and the
    thesis's own best glossary shows Delta=0.0000 (p=1.07).
  * exp17: on `whisper-small`, prompt injection was actively HARMFUL --
    -11.7pp, p=0.0064. But that test used only 20 sessions, a
    large-model-derived glossary, and a single fixed term count.

So the open question is not "which terms should we pick" (a selection
problem) but the prior one: **is there any operating point at which
injection helps a weak model?** If not, no selection architecture --
graph-based or otherwise -- can rescue it, and that should be established
before building one.

Design
------
Full 126 sessions on `whisper-small` (10.2% word error rate, i.e. real
headroom, vs large-v3's 2.7%). Sweep the number of injected terms:
0 (baseline), 1, 3, 6, 12, 25. Prompt-crowding is the leading hypothesis
for exp17's harm -- a 244M model has far less capacity to absorb a long
term list than a 1.55B one -- so the sweep is over prompt budget
specifically.

Scored the same way as exp12/exp17: occurrence-counted recall of GROUNDED
glossary terms against EPIC's gold Spanish transcript. No MT, no
interpreter reference, so this isolates the ASR effect. Grounded-only
throughout, per exp22 -- ungrounded candidates cannot be recovered by
definition and would dilute the measurement.

DECODE COLLAPSE, found in the smoke test and measured separately
-----------------------------------------------------------------
Prompt conditioning on a small model can make Whisper drop most of an
utterance. Observed directly at 6 injected terms on a session where 0, 3
and 12 terms all decoded correctly: output was "por Turquia en 2003 en la
via de la adhesion." -- the tail only, with the entire opening lost.

This is NOT gradual prompt-crowding; it is a sporadic catastrophic
failure, and it is the most likely explanation for exp17's -11.7pp result
(occasional total failures dragging the mean, rather than smooth
degradation). It must be measured separately or the sweep conflates "did
injection help this term" with "did the decode survive at all" -- the same
distinction exp04 drew for degenerate repetition at the injection stage.

Each decode is therefore length-checked against its own no-injection
baseline. Outputs under COLLAPSE_RATIO of baseline length are flagged, and
results are reported both including and excluding them.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from methods.injection.small_model_apply import transcribe_with_plan  # noqa: E402
from scripts.common.metrics import term_acc  # noqa: E402

MODEL_NAME = "openai/whisper-small"
DEFAULT_GLOSSARY = "fused_sugd_gemini"
BASELINE_FILE = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
RESULTS_DIR = REPO_ROOT / "experiments/exp23_weak_asr_headroom/results"
BUDGETS = [0, 1, 3, 6, 12, 25]
COLLAPSE_RATIO = 0.6  # output shorter than 60% of the baseline decode = collapsed

_MANIFEST: dict[str, str] | None = None


def audio_path(sid: str) -> str:
    global _MANIFEST
    if _MANIFEST is None:
        pairs = [json.loads(l) for l in (REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl").open()]
        _MANIFEST = {p["source_text_id"]: p["source_media_file"] for p in pairs}
    return _MANIFEST[sid]


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.casefold())
    return "".join(c for c in s if unicodedata.category(c) != "Mn").strip(".,;:!?¿¡\"'()")


def grounded_terms(sid: str, gold: str, gdir: Path) -> list[str]:
    fp = gdir / f"{sid}.json"
    if not fp.exists():
        return []
    d = json.loads(fp.read_text())
    src = set(_norm(x) for x in gold.split())
    out = []
    for c in d["candidates"]:
        t = c["term"]
        toks = _norm(t).split()
        if toks and all(x in src for x in toks):
            out.append(t)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--glossary", default=DEFAULT_GLOSSARY,
                    help="Glossary dir name under data/glossaries/discovered/. "
                         "Use 'oracle_small_errors' for the ceiling test: terms the model "
                         "demonstrably gets wrong (built from exp18's gold-transcript labels).")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = args.model.split("/")[-1] + "_" + args.glossary
    gdir = REPO_ROOT / "data/glossaries/discovered" / args.glossary
    if args.checkpoint is None:
        sfx = f"_shard{args.shard}of{args.num_shards}" if args.num_shards > 1 else ""
        args.checkpoint = RESULTS_DIR / f".checkpoint_{tag}{sfx}.json"

    def log(m):
        print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

    allb = [json.loads(l) for l in BASELINE_FILE.open()]
    if args.limit:
        allb = allb[: args.limit]
    baseline = [b for i, b in enumerate(allb) if i % args.num_shards == args.shard]
    log(f"exp23 headroom sweep [{args.model} / {args.glossary}] budgets={BUDGETS}: shard {args.shard}/{args.num_shards}, {len(baseline)} sessions")

    recs: list[dict] = []
    done: set[str] = set()
    if args.checkpoint.exists():
        recs = json.loads(args.checkpoint.read_text())
        done = {r["source_text_id"] for r in recs}
        log(f"Resuming: {len(done)} done")

    t0, n = time.time(), 0
    for i, b in enumerate(baseline, 1):
        sid = b["source_text_id"]
        if sid in done:
            continue
        gold = b["source_normalized"]
        terms_all = grounded_terms(sid, gold, gdir)
        per_budget = {}
        base_len = None
        for k in BUDGETS:
            terms = terms_all[:k]
            asr = transcribe_with_plan(audio_path(sid), args.model, terms, [], [], device=args.device)
            if k == 0:
                base_len = max(len(asr.split()), 1)
            r = term_acc([gold], [asr], glossary=terms_all) if terms_all else None
            collapsed = (len(asr.split()) / base_len) < COLLAPSE_RATIO if base_len else False
            per_budget[str(k)] = {
                "hits": r.hits if r else 0, "total": r.total if r else 0,
                "n_words_out": len(asr.split()), "len_ratio": len(asr.split()) / base_len if base_len else 1.0,
                "collapsed": bool(collapsed),
            }
        recs.append({"source_text_id": sid, "n_grounded": len(terms_all),
                     "baseline_words": base_len, "budgets": per_budget})
        args.checkpoint.write_text(json.dumps(recs, ensure_ascii=False))
        n += 1
        if i % 5 == 0 or i == len(baseline):
            log(f"  [{i}/{len(baseline)}] {sid} ({(time.time()-t0)/max(n,1):.1f}s/session)")

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    sfx = f"_shard{args.shard}of{args.num_shards}" if args.num_shards > 1 else ""
    out = RESULTS_DIR / f"headroom_{tag}{sfx}_{ts}.json"
    out.write_text(json.dumps({"model": args.model, "glossary": args.glossary, "budgets": BUDGETS, "records": recs}, indent=2, ensure_ascii=False))
    log(f"Shard {args.shard} complete: {len(recs)} sessions. Written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
