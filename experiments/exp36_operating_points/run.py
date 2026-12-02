"""exp36 -- is there an operating point where the translation-side bias
helps the targeted terms without hurting everything else?

exp34 showed that the headline setting (uniform w=4, six terms) raises
TermAcc on the injected terms but lowers it on the independent,
discovery-blind list and lowers COMET-Kiwi. This re-scores every saved
MT-side variant, with no new decoding:

  exp32 weight sweep (N=6; w = 1, 2, 4, 6, 8) and budget sweep (w=4;
  N = 1, 3, 12, 25), whisper-large-v3 and whisper-small, each paired
  with the unbiased arm saved in the same file;
  exp30 counterfactually gated and sentence-scoped variants, all three
  scales, paired with exp29's unbiased arm for the same model.

Metrics: TermAcc on the injected terms (saved hits/total), TermAcc on the
independent oracle list (all sessions and collapse-free sessions),
COMET-Kiwi (gold Spanish source), BLEU, chrF, collapsed sessions.

    CUDA_VISIBLE_DEVICES=1 python experiments/exp36_operating_points/run.py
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

OUT = REPO / "experiments/exp36_operating_points/results"
R30 = REPO / "experiments/exp30_counterfactual_dual_gate/results"
R32 = REPO / "experiments/exp32_mt_sweep/results"
DEVICE = "cuda:0"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E34 = _load("exp34_run", REPO / "experiments/exp34_headline_quality_oracle/run.py")
E28 = E34.E28


def records(path: Path) -> dict:
    d = json.loads(path.read_text())
    return {r["source_text_id"]: r for r in (d if isinstance(d, list) else d.values())}


def conditions() -> dict:
    """{model: [(name, base_arm {sid: {mt,hits,total}}, cond_arm {...})]}"""
    out: dict = {}
    for model in ("whisper-large-v3", "whisper-small"):
        rows = out.setdefault(model, [])
        for w in ("1.0", "2.0", "4.0", "6.0", "8.0"):
            r = records(R32 / f".checkpoint_{model}_fused_sugd_llm_weight_{w}.json")
            rows.append((f"w={w[:-2]} N=6", {s: v["base"] for s, v in r.items()},
                         {s: v["bias"] for s, v in r.items()}))
        for n in ("1", "3", "12", "25"):
            r = records(R32 / f".checkpoint_{model}_fused_sugd_llm_budget_{n}.json")
            rows.append((f"w=4 N={n}", {s: v["base"] for s, v in r.items()},
                         {s: v["bias"] for s, v in r.items()}))
    for model, gated_suffix in (("whisper-large-v3", "_binary"), ("whisper-small", ""),
                                ("whisper-base", "")):
        base = {s: v["asr0_mt0"] for s, v in records(E34.CKPTS[model]).items()}
        rows = out.setdefault(model, [])
        for label, suffix in (("gated", gated_suffix), ("scoped", "_scoped")):
            f = R30 / f".checkpoint_{model}_fused_sugd_llm{suffix}.json"
            if f.exists():
                rows.append((label, base, {s: v["gated"] for s, v in records(f).items()}))
    return out


def kiwi_table(sessions: dict, conds: dict) -> dict:
    """COMET-Kiwi once per unique (session, hypothesis) pair."""
    from methods.eval.comet_kiwi import corpus_comet_kiwi

    keys = sorted({(s, arm[s]["mt"]) for rows in conds.values() for _, b, c in rows
                   for arm in (b, c) for s in arm if s in sessions})
    print(f"COMET-Kiwi on {len(keys)} unique outputs", flush=True)
    sc = corpus_comet_kiwi([sessions[s]["source"] for s, _ in keys], [t for _, t in keys],
                           normalize=False, gpus=1, device=DEVICE)["segment_scores"]
    return dict(zip(keys, sc))


def summarize(sessions: dict, oracle: dict, base: dict, cond: dict, kiwi: dict) -> dict:
    sids = sorted(s for s in base if s in cond and s in sessions)
    hb = {s: base[s]["mt"] for s in sids}
    hc = {s: cond[s]["mt"] for s in sids}
    gb = {s: (base[s]["hits"], base[s]["total"]) for s in sids}
    gc = {s: (cond[s]["hits"], cond[s]["total"]) for s in sids}
    ob = {s: v for s, v in E28.score(sessions, hb, oracle).items() if s in hc}
    oc = {s: v for s, v in E28.score(sessions, hc, oracle).items() if s in hc}
    clean = [s for s in sids if not E34.collapsed(hb[s]) and not E34.collapsed(hc[s])]
    dg, pg, _ = E28.paired_bootstrap(gb, gc)
    do, po, _ = E28.paired_bootstrap(ob, oc)
    dcl, pcl, _ = E28.paired_bootstrap({s: ob[s] for s in clean}, {s: oc[s] for s in clean})
    kb, kc = [kiwi[(s, hb[s])] for s in sids], [kiwi[(s, hc[s])] for s in sids]
    bk = paired_bootstrap_mean(kc, kb)
    ref = [sessions[s]["reference"] for s in sids]
    return {
        "n": len(sids), "n_clean": len(clean),
        "gloss_base": E28.agg(gb)[0], "gloss_cond": E28.agg(gc)[0], "gloss_delta": dg, "gloss_p": pg,
        "oracle_base": E28.agg(ob)[0], "oracle_cond": E28.agg(oc)[0], "oracle_delta": do, "oracle_p": po,
        "oracle_clean_delta": dcl, "oracle_clean_p": pcl,
        "kiwi_base": sum(kb) / len(sids), "kiwi_cond": sum(kc) / len(sids),
        "kiwi_delta": bk["delta"], "kiwi_p": bk["p_value"],
        "bleu_base": corpus_bleu(ref, [hb[s] for s in sids], normalize=False),
        "bleu_cond": corpus_bleu(ref, [hc[s] for s in sids], normalize=False),
        "chrf_base": corpus_chrf(ref, [hb[s] for s in sids], normalize=False),
        "chrf_cond": corpus_chrf(ref, [hc[s] for s in sids], normalize=False),
        "collapsed_base": sum(E34.collapsed(hb[s]) for s in sids),
        "collapsed_cond": sum(E34.collapsed(hc[s]) for s in sids),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sessions = E28.load_baseline()
    _, oracle = E34.term_lists(sessions)
    conds = conditions()
    kiwi = kiwi_table(sessions, conds)

    report = {"generated": datetime.now().isoformat(timespec="seconds"), "models": {}}
    for model, rows in conds.items():
        print(f"\n{model}")
        hdr = (f"{'condition':<12}{'injected TA':>17}{'p':>8}{'oracle dTA':>11}{'p':>8}"
               f"{'clean d':>9}{'p':>8}{'Kiwi d':>8}{'p':>8}{'BLEU':>13}{'coll':>7}")
        print(hdr)
        print("-" * len(hdr))
        report["models"][model] = {}
        for name, base, cond in rows:
            r = summarize(sessions, oracle, base, cond, kiwi)
            report["models"][model][name] = r
            print(f"{name:<12}{r['gloss_base']:8.4f}>{r['gloss_cond']:.4f}{r['gloss_p']:8.4f}"
                  f"{r['oracle_delta']:+11.4f}{r['oracle_p']:8.4f}{r['oracle_clean_delta']:+9.4f}"
                  f"{r['oracle_clean_p']:8.4f}{r['kiwi_delta']:+8.4f}{r['kiwi_p']:8.4f}"
                  f"{r['bleu_base']:7.2f}>{r['bleu_cond']:5.2f}{r['collapsed_base']:3d}>{r['collapsed_cond']:<3d}",
                  flush=True)

    f = OUT / f"operating_points_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {f.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
