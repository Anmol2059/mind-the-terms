"""Build a per-model ORACLE glossary: the gold-transcript words that a given
ASR model demonstrably FAILED to produce.

Purpose
-------
exp12 showed injection has almost no headroom on `whisper-large-v3` because
baseline ASR is already 92-99% correct on the terms discovery proposes. But
that measures "these particular candidates were easy", not "injection cannot
help". The sharper question is a CEILING one:

    Given a PERFECT discovery method -- one that proposes exactly the words
    the model gets wrong -- does injection help, and at what prompt budget?

This glossary is that perfect discovery method. It is built from exp18's
per-word gold-transcript correctness labels, so it is NOT deployable (it
uses labels that are unavailable at inference). It exists to establish
whether the headroom exists at all, before any effort goes into a
discovery/selection architecture that would try to reach it.

Terms = gold-transcript tokens absent from the model's own decode, minus
function words and short tokens (same stoplist convention as exp20).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import unicodedata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

D = REPO_ROOT / "experiments/exp18_word_error_detection/results"
STOP = set("""el la los las un una de del al a en y o pero que como para por con sin sobre entre desde
hasta este esta ese esa su sus mi se lo le les nos me te si no ya muy mas más también todo toda todos
cuando donde quien cual es son era eran ser estar hay he ha han hemos voy vamos tiene tienen puede
pueden debe deben porque""".split())

# Spanish number words. EPIC's gold transcript spells numbers out ("dos mil
# tres") while Whisper emits digits ("2003"), so every number in the corpus
# registers as a "missed" gold token. exp19 measured this as 21.7% of all
# raw error labels. These are formatting mismatches, not recoverable
# terminology errors -- injecting "tres" to make Whisper write a word
# instead of a digit is not a terminology win, and would make the ceiling
# experiment measure the wrong thing entirely.
NUMBERS = set("""cero uno una dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce
quince dieciseis diecisiete dieciocho diecinueve veinte veintiuno veintidos veintitres veinticuatro
veinticinco veintiseis veintisiete veintiocho veintinueve treinta cuarenta cincuenta sesenta setenta
ochenta noventa cien ciento cientos doscientos trescientos cuatrocientos quinientos seiscientos
setecientos ochocientos novecientos mil millon millones primero segundo tercero cuarto quinto sexto
septimo octavo noveno decimo""".split())

# EPIC transcript-convention annotation markers (hesitations, truncations).
# Whisper never emits these; they are annotation, not speech content.
ANNOTATION_PREFIXES = ("-", "<", "[")


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.casefold())
    return "".join(c for c in s if unicodedata.category(c) != "Mn").strip(".,;:!?¿¡\"'()")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="", help='exp18 checkpoint tag: "" for large-v3, "_whisper-small", etc.')
    ap.add_argument("--out", required=True, help="glossary dir name under data/glossaries/discovered/")
    ap.add_argument("--cap", type=int, default=30)
    args = ap.parse_args()

    base = {json.loads(l)["source_text_id"]: json.loads(l)
            for l in (REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl").open()}
    pairs = {p["source_text_id"]: p for p in
             (json.loads(l) for l in (REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl").open())}

    recs, seen = [], set()
    for sh in (0, 1):
        f = D / f".checkpoint_signals{args.tag}_shard{sh}of2.json"
        if not f.exists():
            print(f"missing {f}"); return 1
        for r in json.loads(f.read_text()):
            if r["source_text_id"] in seen:
                continue
            seen.add(r["source_text_id"]); recs.append(r)

    out_dir = REPO_ROOT / "data/glossaries/discovered" / args.out
    os.makedirs(out_dir, exist_ok=True)
    tot = nsess = 0
    for r in recs:
        sid = r["source_text_id"]
        if sid not in base:
            continue
        # Keep the ORIGINAL gold surface form; normalize only for comparison.
        # Storing the normalized token strips Spanish accents ("señoras" ->
        # "senoras", "mañana" -> "manana"), which would inject a string that
        # never appears in the transcript -- the exact ungrounded-term defect
        # exp13 diagnosed and exp20 hit once already. Second occurrence of the
        # same bug; caught before the glossary was used.
        raw_toks = [x.strip(".,;:!?¿¡\"'()") for x in base[sid]["source_normalized"].split()]
        hyp = set(_norm(w["word"]) for w in r["words"])
        cands, seenw = [], set()
        for raw in raw_toks:
            g = _norm(raw)
            if (g and g not in hyp and g not in STOP and g not in NUMBERS
                    and len(g) > 3 and g not in seenw
                    and not g.startswith(ANNOTATION_PREFIXES)
                    and not any(ch.isdigit() for ch in g)):
                seenw.add(g); cands.append(raw)
        tot += len(cands); nsess += 1
        m = pairs.get(sid, {})
        (out_dir / f"{sid}.json").write_text(json.dumps(
            {"source_text_id": sid, "event_id": m.get("event_id"),
             "specific_topic": m.get("specific_topic"),
             "candidates": [{"term": c, "score": 1.0} for c in cands[: args.cap]]},
            ensure_ascii=False, indent=2))
    print(f"{args.out}: {nsess} sessions, {tot} oracle error-terms, avg {tot/max(nsess,1):.1f}/session")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
