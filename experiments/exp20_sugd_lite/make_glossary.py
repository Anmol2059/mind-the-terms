"""exp20: SUGD-lite -- a cheaper, cleaner variant of this thesis's own
discovery method, derived directly from two exp18/exp19 findings.

The two findings this acts on
------------------------------
1. exp18 (word-level error detection, 126 sessions, 21,848 words):
   `decoder_entropy` detects real ASR errors at AUC 0.918 [0.894, 0.938],
   while `sample_disagreement` reaches only 0.798 -- and COMBINING them
   does not beat entropy alone (0.910 vs 0.918). SUGD computes both.
   The disagreement half costs **5 extra sampled decodes per chunk** and,
   on this evidence, contributes nothing once entropy is present.

2. exp19 (glossary quality audit): SUGD proposes function words and
   non-terminology as "domain terms" **18.5% of the time** -- the worst
   rate of any discovery method in this thesis (LLM-based methods:
   0.5-2.6%). Its scoring is sound; its candidate *filtering* is not.

SUGD-lite therefore = entropy-only ranking (dropping the 5-sample
disagreement pass entirely) + an explicit function-word / short-token
filter. Predicted effect: ~5x cheaper discovery, materially cleaner
candidates, and no loss in detection quality.

This is a genuine, evidence-driven simplification of the thesis's own
contribution, not a new method -- and it is falsifiable: if SUGD-lite's
glossary scores worse downstream, the simplification is wrong and that is
the result.

Costs no GPU: reuses the per-word decoder_entropy already extracted for
all 126 sessions by exp18.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

SIGNALS_DIR = REPO_ROOT / "experiments/exp18_word_error_detection/results"
GLOSSARY_ROOT = REPO_ROOT / "data/glossaries/discovered"
TOP_N = 30  # same cap as every other glossary in this repo

# Same stoplist used for exp19's junk-term audit, so the filter and the
# metric that motivated it are consistent.
STOP_ES = set("""el la los las un una unos unas de del al a en y o u pero que como para por con sin
sobre entre desde hasta este esta estos estas ese esa eso aquel aquella su sus mi mis tu tus se lo le
les nos me te ti si no ya muy mas más también tanto todo toda todos todas otro otra otros otras
cuando donde quien cual cuyo cuyos es son era eran fue fueron ser estar está están hay he ha han
hemos había habían voy vamos va van tiene tienen tener puede pueden poder debe deben deber
señor señora señores señoras gracias buenos días bien pues así aquí allí ahora entonces
muchas gran más menos nada algo alguien nadie cada mismo misma tan tal vez sólo solo
""".split())


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.casefold())
    return "".join(c for c in s if unicodedata.category(c) != "Mn").strip(".,;:!?¿¡\"'()")


def keep(word: str) -> bool:
    """Filter addressing exp19's 18.5% junk-term finding."""
    n = _norm(word)
    if not n:
        return False
    if n in STOP_ES:
        return False
    if len(n) <= 3:
        return False
    if re.fullmatch(r"[\d.,%]+", n):  # digits: EPIC gold spells them as words
        return False
    return True


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--filter", dest="do_filter", action="store_true", default=True)
    ap.add_argument("--no-filter", dest="do_filter", action="store_false",
                    help="Ablation: entropy-only ranking WITHOUT the function-word filter, "
                         "to separate the two changes.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    paths = sorted(SIGNALS_DIR.glob("signals_2*.json")) or \
            [p for p in SIGNALS_DIR.glob(".checkpoint_signals_shard*.json") if "whisper" not in p.name]
    recs, seen = [], set()
    for p in paths:
        raw = json.loads(p.read_text())
        for r in (raw["records"] if isinstance(raw, dict) else raw):
            if r["source_text_id"] in seen:
                continue
            seen.add(r["source_text_id"]); recs.append(r)
    print(f"Loaded per-word signals for {len(recs)} sessions")

    name = args.out or ("sugd_lite" if args.do_filter else "sugd_lite_nofilter")
    out_dir = GLOSSARY_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = {p["source_text_id"]: p for p in
             (json.loads(l) for l in (REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl").open())}

    n_kept = n_dropped = 0
    for r in recs:
        sid = r["source_text_id"]
        # Best (highest) entropy per distinct word, keyed on the normalized
        # form for de-duplication but STORING THE ORIGINAL SURFACE FORM.
        # Storing the normalized key instead strips Spanish accents
        # ("señor" -> "senor", "ejército" -> "ejercito"), which produces
        # exactly the ungrounded-term defect exp13 diagnosed: an injected
        # string that never appears in the real transcript.
        best: dict[str, tuple[str, float]] = {}
        for w in r["words"]:
            if args.do_filter and not keep(w["word"]):
                n_dropped += 1
                continue
            n_kept += 1
            surface = w["word"].strip(".,;:!?¿¡\"'()")
            key = _norm(w["word"])
            if not key:
                continue
            e = float(w["decoder_entropy"])
            if key not in best or e > best[key][1]:
                best[key] = (surface, e)
        ranked = sorted(best.values(), key=lambda kv: -kv[1])[:TOP_N]
        meta = pairs.get(sid, {})
        (out_dir / f"{sid}.json").write_text(json.dumps({
            "source_text_id": sid, "event_id": meta.get("event_id"),
            "specific_topic": meta.get("specific_topic"),
            "candidates": [{"word": w, "score": s} for w, s in ranked],
        }, ensure_ascii=False, indent=2))

    total = n_kept + n_dropped
    print(f"Wrote {len(recs)} glossaries to {out_dir}")
    if args.do_filter:
        print(f"Filter dropped {n_dropped}/{total} word tokens ({n_dropped/total*100:.1f}%) "
              f"as function words / short tokens / digits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
