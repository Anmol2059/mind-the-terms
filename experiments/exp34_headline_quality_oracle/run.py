"""exp34 -- does the translation-side TermAcc gain hold on the independent,
discovery-blind term list, and what does MT-side biasing cost in quality?

No new decoding. Re-scores exp29's saved per-session outputs (all four
ASR x MT arms, three Whisper scales) on:
  1. the headline grounded glossary (reproduces exp29's TermAcc),
  2. exp28's independent oracle list (the ICASSP Table 1 list),
  3. COMET-Kiwi (gold Spanish source), COMET-DA, BLEU, chrF,
  4. decoder collapse: longest run of one repeated token >= 6.

These are the two questions a reviewer will ask of the headline result:
is the gain an artefact of scoring on the injected terms themselves, and
what happens to translation quality.

`score_conditions` is reused by exp35 (trained MT baseline).

Run on one free GPU, e.g.:
    CUDA_VISIBLE_DEVICES=1 python experiments/exp34_headline_quality_oracle/run.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from methods.eval.bleu_chrf import corpus_bleu, corpus_chrf  # noqa: E402
from methods.eval.significance import paired_bootstrap_mean  # noqa: E402

OUT = REPO / "experiments/exp34_headline_quality_oracle/results"
R29 = REPO / "experiments/exp29_nllb_side_injection/results"
TERM_CACHE = REPO / "data/cache/term_translations_es_en.json"
CKPTS = {
    "whisper-large-v3": R29 / ".checkpoint_REAL_whisper-large-v3_fused_sugd_llm.json",
    "whisper-small": R29 / ".checkpoint_whisper-small_fused_sugd_llm.json",
    "whisper-base": R29 / ".checkpoint_whisper-base_fused_sugd_llm.json",
}
ARMS = ["asr0_mt0", "asr0_mt1", "asr1_mt0", "asr1_mt1"]
DEVICE = "cuda:0"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E28 = _load("exp28_run", REPO / "experiments/exp28_fair_comparison/run.py")
E29 = _load("exp29_run", REPO / "experiments/exp29_nllb_side_injection/run.py")


def max_run(text: str) -> int:
    best = run = 0
    prev = None
    for t in text.lower().split():
        run = run + 1 if t == prev else 1
        prev = t
        best = max(best, run)
    return best


def collapsed(text: str) -> bool:
    return max_run(text) >= 6


def term_lists(sessions: dict) -> tuple[dict, dict]:
    """(headline grounded glossary, independent oracle list), English forms."""
    cache = json.loads(TERM_CACHE.read_text())
    head = {s: E29.en_terms_for(s, "fused_sugd_llm", cache) for s in sessions}
    oracle = {s: E28.to_english(v) for s, v in E28.build_independent_oracle(sessions).items()}
    return head, oracle


def score_conditions(sessions: dict, conds: dict[str, dict[str, str]], base: str,
                     head: dict, oracle: dict, comet: bool = True) -> dict:
    """Score every condition {name: {sid: hypothesis}} against `base`.

    TermAcc significance: session bootstrap on pooled hits/total (exp28's
    test). COMET significance: paired bootstrap on per-session scores.
    """
    sids = sorted(s for s in sessions if all(s in c for c in conds.values()))
    src = [sessions[s]["source"] for s in sids]
    ref = [sessions[s]["reference"] for s in sids]
    res: dict = {"n_sessions": len(sids), "conditions": {}}

    kiwi_fn = da_fn = None
    if comet:
        from methods.eval.comet_da import corpus_comet_da
        from methods.eval.comet_kiwi import corpus_comet_kiwi
        kiwi_fn, da_fn = corpus_comet_kiwi, corpus_comet_da

    per_head, per_orc, kiwi, da = {}, {}, {}, {}
    for name, hyp_by in conds.items():
        hyps = [hyp_by[s] for s in sids]
        per_head[name] = E28.score(sessions, hyp_by, head)
        per_orc[name] = E28.score(sessions, hyp_by, oracle)
        row = {
            "termacc_glossary": E28.agg(per_head[name])[0],
            "termacc_oracle": E28.agg(per_orc[name])[0],
            "bleu": corpus_bleu(ref, hyps, normalize=False),
            "chrf": corpus_chrf(ref, hyps, normalize=False),
            "collapsed_sessions": sum(collapsed(h) for h in hyps),
        }
        if comet:
            kiwi[name] = kiwi_fn(src, hyps, normalize=False, gpus=1, device=DEVICE)["segment_scores"]
            da[name] = da_fn(src, ref, hyps, normalize=False, gpus=1)["segment_scores"]
            row["comet_kiwi"] = sum(kiwi[name]) / len(sids)
            row["comet_da"] = sum(da[name]) / len(sids)
        res["conditions"][name] = row
        print(f"  scored {name}", flush=True)

    for name, row in res["conditions"].items():
        if name == base:
            continue
        d, p, ci = E28.paired_bootstrap(per_head[base], per_head[name])
        row["glossary_delta"], row["glossary_p"] = d, p
        d, p, ci = E28.paired_bootstrap(per_orc[base], per_orc[name])
        row["oracle_delta"], row["oracle_p"], row["oracle_ci"] = d, p, list(ci)
        if comet:
            b = paired_bootstrap_mean(kiwi[name], kiwi[base])
            row["kiwi_delta"], row["kiwi_p"] = b["delta"], b["p_value"]
            b = paired_bootstrap_mean(da[name], da[base])
            row["da_delta"], row["da_p"] = b["delta"], b["p_value"]
        # oracle TermAcc on sessions where neither arm collapsed
        clean = {s for s in sids if not collapsed(conds[base][s]) and not collapsed(conds[name][s])}
        pb = {s: v for s, v in per_orc[base].items() if s in clean}
        pn = {s: v for s, v in per_orc[name].items() if s in clean}
        d, p, _ = E28.paired_bootstrap(pb, pn)
        row["oracle_clean"] = {"n": len(clean), "base": E28.agg(pb)[0],
                               "cond": E28.agg(pn)[0], "delta": d, "p": p}
    return res


def print_table(title: str, res: dict, base: str) -> None:
    print(f"\n{title}  (n={res['n_sessions']})")
    hdr = f"{'condition':<18}{'TA-gloss':>9}{'TA-oracle':>10}{'p':>8}{'Kiwi':>8}{'p':>8}{'DA':>7}{'BLEU':>7}{'chrF':>7}{'coll':>5}"
    print(hdr)
    print("-" * len(hdr))
    for name, r in res["conditions"].items():
        po = "" if name == base else f"{r['oracle_p']:.4f}"
        pk = "" if name == base or "kiwi_p" not in r else f"{r['kiwi_p']:.4f}"
        print(f"{name:<18}{r['termacc_glossary']:9.4f}{r['termacc_oracle']:10.4f}{po:>8}"
              f"{r.get('comet_kiwi', float('nan')):8.4f}{pk:>8}{r.get('comet_da', float('nan')):7.4f}"
              f"{r['bleu']:7.2f}{r['chrf']:7.2f}{r['collapsed_sessions']:5d}")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sessions = E28.load_baseline()
    head, oracle = term_lists(sessions)
    n_orc = sum(len(v) for v in oracle.values())
    print(f"{len(sessions)} sessions; oracle list: {n_orc} terms with English forms")

    sanity = E28.agg(E28.score(sessions, {s: sessions[s]["mt_output"] for s in sessions}, oracle))[0]
    print(f"sanity: exp01 cascade on oracle list = {sanity:.4f} (thesis Table 1: 0.7828)")

    report = {"generated": datetime.now().isoformat(timespec="seconds"),
              "oracle_sanity_exp01": sanity, "models": {}}
    for model, ck in CKPTS.items():
        recs = {r["source_text_id"]: r for r in json.loads(ck.read_text())}
        conds = {arm: {s: recs[s][arm]["mt"] for s in recs} for arm in ARMS}
        res = score_conditions(sessions, conds, "asr0_mt0", head, oracle)
        print_table(model, res, "asr0_mt0")
        report["models"][model] = res

    f = OUT / f"headline_quality_oracle_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {f.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
