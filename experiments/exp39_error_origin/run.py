"""exp39 -- for the terminology gain our MT-side bias produces, how much of
it comes from occurrences where Whisper already had the Spanish term right,
versus occurrences where Whisper itself got it wrong?

The paper's causal claim is "the correct Spanish term was already reaching
NLLB; the bias fixes NLLB's choice of English word." That is currently
backed by one aggregate stat (Whisper is already correct on 92-99% of
candidate terms, measured separately). This checks the claim directly, on
the same occurrence-counted TermAcc metric the paper reports everywhere
else (methods/eval/term_acc.py), applied per term per session: for every
occurrence of an injected term in the interpreter reference, we record
whether Whisper's own transcript has the Spanish form, and whether the
unbiased/biased NLLB outputs have the English form. Summing the
occurrence-level hit counts, split by whether ASR already had it right,
reconciles exactly with exp37's reported delta (it is the same metric,
just decomposed instead of pooled).

Pure analysis of already-saved ASR transcripts, gold source, and the
unbiased/biased NLLB outputs from exp37 -- no decoding, no GPU.

    python experiments/exp39_error_origin/run.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from methods.eval.normalization import normalize_epic_transcript  # noqa: E402
from scripts.common.metrics import term_acc  # noqa: E402

RESULTS = REPO / "experiments/exp39_error_origin/results"
R37 = REPO / "experiments/exp37_asr_grounded_w2/results"
MODELS = ["whisper-large-v3", "whisper-small", "whisper-base"]
WEIGHT = 2.0


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E34 = _load("exp34_run", REPO / "experiments/exp34_headline_quality_oracle/run.py")
E32 = _load("exp32_run", REPO / "experiments/exp32_mt_sweep/run.py")


def decompose(model: str, cache: dict, sessions: dict) -> dict:
    asr = E32.load_asr_checkpoint(model, "fused_sugd_llm")
    biased = json.loads((R37 / f".checkpoint_{model}_w{WEIGHT:g}.json").read_text())
    base = {r["source_text_id"]: r["asr0_mt0"]["mt"] for r in json.loads(E34.CKPTS[model].read_text())}

    rows = []
    for sid in sorted(set(sessions) & set(asr) & set(biased) & set(base)):
        gold_es = sessions[sid]["source"]
        asr_text = asr[sid]["baseline"]["asr"]
        ref = normalize_epic_transcript(sessions[sid]["reference"])
        hyp_base = normalize_epic_transcript(base[sid])
        hyp_bias = normalize_epic_transcript(biased[sid])

        candidates = json.loads((REPO / "data/glossaries/discovered/fused_sugd_llm" / f"{sid}.json").read_text())
        # same top-6 grounded selection as exp32/exp37
        src_terms = term_acc([gold_es], [gold_es], [c.get("term") or c.get("word")
                                                     for c in candidates.get("candidates", [])
                                                     if c.get("term") or c.get("word")])
        grounded_terms = []
        for c in candidates.get("candidates", []):
            if len(grounded_terms) >= 6:
                break
            es_term = c.get("term") or c.get("word")
            if not es_term:
                continue
            hits, total = src_terms.per_term.get(es_term, (0, 0))
            if total == 0:  # not present in gold source -> not grounded
                continue
            en_term = cache.get(es_term)
            if not en_term:
                continue
            grounded_terms.append((es_term, en_term))

        for es_term, en_term in grounded_terms:
            # occurrences of the EN term actually present in the reference (scorable)
            ref_r = term_acc([ref], [ref], [en_term])
            _, n_ref = ref_r.per_term.get(en_term, (0, 0))
            if n_ref == 0:
                continue
            # is the Spanish form present in Whisper's own transcript?
            asr_r = term_acc([gold_es], [asr_text], [es_term])
            asr_hits, asr_total = asr_r.per_term.get(es_term, (0, 0))
            asr_ok = asr_total > 0 and asr_hits == asr_total

            before_r = term_acc([ref], [hyp_base], [en_term])
            after_r = term_acc([ref], [hyp_bias], [en_term])
            before_hits, _ = before_r.per_term.get(en_term, (0, n_ref))
            after_hits, _ = after_r.per_term.get(en_term, (0, n_ref))

            rows.append({
                "session": sid, "es_term": es_term, "en_term": en_term,
                "n_occurrences_in_ref": n_ref, "asr_correct": asr_ok,
                "hits_before": before_hits, "hits_after": after_hits,
            })
    return {"model": model, "rows": rows}


def summarize(rows: list[dict]) -> dict:
    def agg(group):
        n = sum(r["n_occurrences_in_ref"] for r in group)
        before = sum(r["hits_before"] for r in group)
        after = sum(r["hits_after"] for r in group)
        return {"n_occurrences": n, "hits_before": before, "hits_after": after,
                "termacc_before": before / n if n else None,
                "termacc_after": after / n if n else None,
                "hit_gain": after - before}

    asr_ok = [r for r in rows if r["asr_correct"]]
    asr_bad = [r for r in rows if not r["asr_correct"]]
    overall = agg(rows)
    ok_stats = agg(asr_ok)
    bad_stats = agg(asr_bad)
    total_gain = overall["hit_gain"]
    return {
        "overall": overall,
        "asr_already_correct": ok_stats,
        "asr_already_wrong": bad_stats,
        "share_of_hit_gain_from_asr_already_correct":
            (ok_stats["hit_gain"] / total_gain) if total_gain else None,
    }


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    sessions = E34.E28.load_baseline()
    cache = json.loads(E34.TERM_CACHE.read_text())

    report = {"generated": datetime.now().isoformat(timespec="seconds"), "models": {}}
    for model in MODELS:
        data = decompose(model, cache, sessions)
        summ = summarize(data["rows"])
        report["models"][model] = summ
        print(f"\n=== {model} ===")
        print(f"  overall:            {summ['overall']}")
        print(f"  ASR already correct: {summ['asr_already_correct']}")
        print(f"  ASR already wrong:   {summ['asr_already_wrong']}")
        share = summ["share_of_hit_gain_from_asr_already_correct"]
        print(f"  share of the hit gain from occurrences where ASR was already correct: "
              f"{share:.1%}" if share is not None else "  n/a")

    f = RESULTS / f"error_origin_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {f.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
