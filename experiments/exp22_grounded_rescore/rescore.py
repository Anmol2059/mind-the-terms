"""exp22: re-score every reported TermAcc over GROUNDED terms only.

The problem (exp19 Objection 6)
--------------------------------
`score_dynamic.py` translates each glossary term es->en and scores TermAcc
against that translated list. A candidate that is ALREADY English
("turkey" rather than "Turquia") passes through es->en translation
roughly unchanged and then matches the English interpreter reference more
easily than a genuinely translated Spanish term would. The untranslated-
English-term bug therefore inflates the METRIC, not merely the injection.

Contamination is concentrated in the top-6 that actually get ranked,
injected and scored (RRF promotes LLM-proposed, English-prone terms):
48.3% ungrounded for the thesis's headline `fused_sugd_llm`.

This script recomputes TermAcc over the IDENTICAL system outputs, with the
term list restricted to candidates that genuinely appear in EPIC's gold
Spanish source transcript. No re-decoding: the outputs are unchanged, only
the metric's term population changes.

Grounded = every token of the candidate appears in the session's gold
Spanish transcript (accent- and case-normalized), the same criterion used
throughout exp12/exp13/exp19/exp20.
"""

from __future__ import annotations

import json
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from methods.cascade.nllb_mt import translate  # noqa: E402
from scripts.common.metrics import term_acc  # noqa: E402

RESULTS_DIR = REPO_ROOT / "experiments/exp22_grounded_rescore/results"
R = REPO_ROOT / "experiments/exp04_injection_ablation/results"

# (label, scored-result json, glossary dir, candidate key)
CONDITIONS = [
    ("fused_sugd_llm (Ch.7 headline)", R / "dynamic_fused_sugd_llm_tau0.01_beta100.0_2026-08-25_02-46-06.json", "fused_sugd_llm", "term"),
    ("fused_sugd_gemini (exp15 best)", R / "dynamic_fused_sugd_gemini_tau0.01_beta100.0_2026-08-28_11-07-04.json", "fused_sugd_gemini", "term"),
    ("fused_sugd_claude (exp15)", R / "dynamic_fused_sugd_claude_tau0.01_beta100.0_2026-08-28_11-07-04.json", "fused_sugd_claude", "term"),
    ("fused_sugd_llm_roundtrip (exp09)", R / "dynamic_fused_sugd_llm_roundtrip_tau0.01_beta100.0_2026-08-27_16-53-32.json", "fused_sugd_llm_roundtrip", "term"),
    ("ragm (exp07)", R / "dynamic_ragm_tau0.01_beta100.0.json", "ragm", "term"),
    ("sugd alone (exp04b)", R / "dynamic_sugd_tau0.01_beta100.0.json", "sugd", "word"),
    ("fused 3-method (exp04)", R / "dynamic_tau0.01_beta100.0_2026-08-24_02-28-51.json", "fused", "term"),
]


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.casefold())
    return "".join(c for c in s if unicodedata.category(c) != "Mn").strip(".,;:!?¿¡\"'()")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    base = {json.loads(l)["source_text_id"]: json.loads(l)
            for l in (REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl").open()}
    cache: dict[str, str] = {}

    def en(t: str) -> str:
        if t not in cache:
            cache[t] = translate(t, device=args.device).strip().rstrip(".").lower()
        return cache[t]

    rows = []
    print(f"{'condition':<36}{'reported':>10}{'grounded':>10}{'delta':>9}{'ungrounded%':>13}")
    for label, path, gdir, key in CONDITIONS:
        if not path.exists():
            cands = sorted(R.glob(path.name.replace(".json", "*.json")))
            if not cands:
                print(f"{label:<36}  [result file not found: {path.name}]")
                continue
            path = cands[-1]
        d = json.loads(path.read_text())
        ah = at = gh = gt = nu = nt = 0
        for u in d["per_utterance"]:
            sid = u["source_text_id"]
            if sid not in base:
                continue
            gp = REPO_ROOT / f"data/glossaries/discovered/{gdir}/{sid}.json"
            if not gp.exists():
                continue
            ref = base[sid]["reference_normalized"]; hyp = u["mt_output"]
            src = set(_norm(x) for x in base[sid]["source_normalized"].split())
            terms = [c[key] for c in json.loads(gp.read_text())["candidates"]]
            grounded = [t for t in terms if all(x in src for x in _norm(t).split())]
            nt += len(terms); nu += len(terms) - len(grounded)
            ra = term_acc([ref], [hyp], glossary=[en(t) for t in terms])
            ah += ra.hits; at += ra.total
            if grounded:
                rg = term_acc([ref], [hyp], glossary=[en(t) for t in grounded])
                gh += rg.hits; gt += rg.total
        if at == 0 or gt == 0:
            continue
        a, g = ah / at, gh / gt
        rows.append({"condition": label, "glossary": gdir, "result_file": path.name,
                     "termacc_reported": a, "termacc_grounded": g, "delta": g - a,
                     "hits_reported": ah, "total_reported": at,
                     "hits_grounded": gh, "total_grounded": gt,
                     "ungrounded_pct": nu / nt * 100})
        print(f"{label:<36}{a:>10.4f}{g:>10.4f}{g-a:>+9.4f}{nu/nt*100:>12.1f}%", flush=True)

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = RESULTS_DIR / f"grounded_rescore_{ts}.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"conditions": rows}, indent=2, ensure_ascii=False))
    print(f"\nWritten: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
