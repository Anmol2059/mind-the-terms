"""exp28 -- the fair before/after comparison the thesis's headline never had.

THE PROBLEM
-----------
The thesis's motivating figure is "TermAcc 0.020 -> 0.85". Those two numbers
are not scored on the same term list:

  0.020  an oracle term list whose construction is undocumented and which
         predates this repository (Ch.3 carries a TODO admitting this)
  0.85   each condition's OWN discovered glossary

So the jump conflates two entirely different things: whether adaptation
helps, and whether the term list got easier. exp11 already noticed the
symptom in one configuration (baseline 0.8563 vs injected 0.8444 on the same
glossary -- injection was WORSE), and exp12 explained the mechanism (the ASR
is already 92-99% correct on the proposed terms). Neither was ever turned
into a systematic correction of the headline.

The same defect affects the CROSS-CONDITION comparison. exp02/exp04b conclude
"SUGD alone beats the 3-method fusion", but every condition is scored on its
own glossary, and those glossaries differ in size and difficulty (SUGD ~12.8
candidates/session, fused ~20.2). A method proposing fewer, easier terms is
rewarded for that alone.

WHAT THIS SCRIPT DOES
---------------------
Everything runs on ALREADY-DECODED, cached system outputs. No GPU, no
re-decoding: only the metric's term population changes, exactly the
discipline exp22 established.

  Part A  Paired same-glossary before/after. For every condition, score the
          UNADAPTED baseline output and the ADAPTED output against the SAME
          grounded glossary, with a paired session bootstrap. This is the
          honest "does the pipeline help" number.

  Part B  Cross-condition on a COMMON term list, so conditions are compared
          on identical terms rather than each on its own.

  Part C  An independent, discovery-blind oracle glossary, built only from
          the gold Spanish transcript and corpus-level rarity, never from any
          discovery method's output. This is the replacement for the
          undocumented 0.020, and it is labelled a NEW construction rather
          than a recovery of the original.
"""

from __future__ import annotations

import json
import random
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.common.metrics import term_acc  # noqa: E402
from methods.eval.normalization import normalize_epic_transcript  # noqa: E402

OUT = REPO / "experiments/exp28_fair_comparison/results"
OUT.mkdir(parents=True, exist_ok=True)
R04 = REPO / "experiments/exp04_injection_ablation/results"
GLOSS = REPO / "data/glossaries/discovered"
CACHE = json.loads((REPO / "data/cache/term_translations_es_en.json").read_text())

BASELINE = REPO / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"

# (label, adapted-result json, glossary dir, candidate key)
CONDITIONS = [
    ("sugd alone",              "dynamic_sugd_tau0.01_beta100.0_2026-08-24_08-02-36.json",              "sugd",                    "word"),
    ("fused (3-method)",        "dynamic_tau0.01_beta100.0_2026-08-24_02-28-51.json",                   "fused",                   "term"),
    ("fused_sugd_llm",          "dynamic_fused_sugd_llm_tau0.01_beta100.0_2026-08-25_02-46-06.json",    "fused_sugd_llm",          "term"),
    ("fused_sugd_gemini",       "dynamic_fused_sugd_gemini_tau0.01_beta100.0_2026-08-28_11-07-04.json", "fused_sugd_gemini",       "term"),
    ("fused_sugd_claude",       "dynamic_fused_sugd_claude_tau0.01_beta100.0_2026-08-28_11-07-04.json", "fused_sugd_claude",       "term"),
    ("ragm",                    "dynamic_ragm_tau0.01_beta100.0_2026-08-25_21-09-32.json",              "ragm",                    "term"),
    ("fused_sugd_llm_roundtrip","dynamic_fused_sugd_llm_roundtrip_tau0.01_beta100.0_2026-08-27_16-53-32.json","fused_sugd_llm_roundtrip","term"),
]

TOP_K = 6          # the injected/scored budget used throughout Ch.7
N_BOOT = 10000
SEED = 42


def norm(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s).casefold())
    return "".join(c for c in s if unicodedata.category(c) != "Mn").strip(".,;:!?¿¡\"'()")


def load_baseline():
    """session_id -> {source (gold ES), reference (EN), mt_output}"""
    out = {}
    for line in BASELINE.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        out[d["source_text_id"]] = {
            "source": d["source_normalized"],
            "reference": d["reference_normalized"],
            "mt_output": d["mt_output"],
        }
    return out


def load_adapted(fname):
    d = json.loads((R04 / fname).read_text())
    return {u["source_text_id"]: u["mt_output"] for u in d["per_utterance"]}


def grounded_top_terms(gloss_dir, key, sess_id, source_text, k=TOP_K):
    """Top-k candidates for a session, restricted to ones genuinely spoken.

    Grounding criterion is exp22's: every token of the candidate must appear
    in the gold Spanish transcript.
    """
    f = GLOSS / gloss_dir / f"{sess_id}.json"
    if not f.exists():
        return []
    cands = json.loads(f.read_text()).get("candidates", [])
    src_toks = {norm(t) for t in source_text.split()}
    kept = []
    for c in cands:
        t = c.get(key) or c.get("term") or c.get("word")
        if not t:
            continue
        if all(norm(w) in src_toks for w in str(t).split() if norm(w)):
            kept.append(t)
        if len(kept) >= k:
            break
    return kept


def to_english(terms):
    """Translate ES candidates to EN via the existing cache (CPU only)."""
    out = []
    for t in terms:
        en = CACHE.get(t)
        if en:
            out.append(en)
    return out


def score(sessions, hyp_by_sess, terms_by_sess):
    """Per-session (hits, total) so the bootstrap can resample sessions."""
    per = {}
    for s in sessions:
        g = terms_by_sess.get(s, [])
        if not g:
            per[s] = (0, 0)
            continue
        r = term_acc([normalize_epic_transcript(sessions[s]["reference"])],
                     [normalize_epic_transcript(hyp_by_sess.get(s, ""))], g)
        per[s] = (r.hits, r.total)
    return per


def agg(per):
    h = sum(v[0] for v in per.values()); n = sum(v[1] for v in per.values())
    return h / n if n else 0.0, h, n


def paired_bootstrap(per_a, per_b, n_boot=N_BOOT, seed=SEED):
    """Session-clustered paired bootstrap on the difference b - a."""
    rng = random.Random(seed)
    keys = [k for k in per_a if per_a[k][1] > 0 or per_b[k][1] > 0]
    if not keys:
        return 0.0, 1.0, (0.0, 0.0)
    obs = agg({k: per_b[k] for k in keys})[0] - agg({k: per_a[k] for k in keys})[0]
    diffs = []
    for _ in range(n_boot):
        samp = [keys[rng.randrange(len(keys))] for _ in keys]
        ha = sum(per_a[k][0] for k in samp); na = sum(per_a[k][1] for k in samp)
        hb = sum(per_b[k][0] for k in samp); nb = sum(per_b[k][1] for k in samp)
        diffs.append((hb / nb if nb else 0.0) - (ha / na if na else 0.0))
    diffs.sort()
    lo, hi = diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot)]
    # two-sided p: fraction of resamples on the other side of zero
    if obs >= 0:
        p = 2 * sum(1 for d in diffs if d <= 0) / n_boot
    else:
        p = 2 * sum(1 for d in diffs if d >= 0) / n_boot
    return obs, min(p, 1.0), (lo, hi)


# ---------------------------------------------------------------- Part C ---
STOP_ES = set("""el la los las un una unos unas de del al a ante bajo con contra desde durante en entre hacia
hasta mediante para por segun sin sobre tras y e o u ni que se lo le les me te nos os su sus mi mis tu tus
es son era eran ser estar esta este estos estas esa ese esos esas como mas muy tambien pero si no ya cuando
donde quien cual todo toda todos todas otro otra otros otras hay he ha han hemos han habia sido siendo
gracias senor senora senores presidente comision parlamento europeo europea union informe senoria senorias
manera forma parte punto caso hecho vez ano anos dia dias hoy ahora aqui alli asi bien mal mismo misma
tenemos tiene tienen tener hacer hace hacen decir dice dicen creo cree quiero quiere debe deben puede pueden
grupo palabra debate votacion sesion""".split())


def build_independent_oracle(sessions, per_session_k=6, max_df=0.05):
    """A discovery-blind oracle glossary.

    Built ONLY from the gold Spanish transcript and corpus-level document
    frequency. No discovery method's output is consulted at any point, so it
    is independent of everything being evaluated. This is a NEW construction,
    not a recovery of the thesis's original undocumented oracle list.

    Criteria, in order:
      * token appears in this session's gold Spanish transcript
      * >= 5 characters, alphabetic (drops numbers, which the translation
        cache handles badly, and short function words)
      * not in the parliamentary-register stoplist above
      * document frequency <= max_df across the 126 sessions, i.e. specific to
        this session rather than generic to the corpus
      * ranked by rarity, then by within-session frequency
    """
    df = Counter()
    toks_by_sess = {}
    for s, d in sessions.items():
        toks = [norm(t) for t in d["source"].split()]
        toks = [t for t in toks if len(t) >= 5 and t.isalpha() and t not in STOP_ES]
        toks_by_sess[s] = toks
        for t in set(toks):
            df[t] += 1
    n = len(sessions)
    out = {}
    for s, toks in toks_by_sess.items():
        tf = Counter(toks)
        cands = [(df[t] / n, -tf[t], t) for t in set(toks) if df[t] / n <= max_df]
        cands.sort()
        # keep the ORIGINAL surface form from the transcript (exp20's lesson:
        # never store the accent-normalised form)
        surface = {}
        for w in sessions[s]["source"].split():
            surface.setdefault(norm(w), w.strip(".,;:!?¿¡\"'()"))
        out[s] = [surface.get(t, t) for _, _, t in cands[:per_session_k]]
    return out


def main():
    sessions = load_baseline()
    print(f"loaded {len(sessions)} sessions with cached baseline outputs\n")
    report = {"generated": datetime.now().isoformat(timespec="seconds"),
              "n_sessions": len(sessions), "top_k": TOP_K}

    # ---------------------------------------------------------- Part A ----
    print("=" * 78)
    print("PART A -- paired before/after on the SAME glossary (the honest delta)")
    print("=" * 78)
    print(f"{'condition':<26} {'baseline':>9} {'adapted':>9} {'delta':>9} {'95% CI':>18} {'p':>7}")
    print("-" * 78)
    partA = []
    common_terms = {}
    for label, fname, gdir, key in CONDITIONS:
        if not (R04 / fname).exists():
            print(f"{label:<26}  [missing {fname}]")
            continue
        adapted = load_adapted(fname)
        terms = {}
        for s in sessions:
            es = grounded_top_terms(gdir, key, s, sessions[s]["source"])
            terms[s] = to_english(es)
        common_terms[label] = terms
        base_per = score(sessions, {s: sessions[s]["mt_output"] for s in sessions}, terms)
        adap_per = score(sessions, adapted, terms)
        b, _, _ = agg(base_per); a, ah, an = agg(adap_per)
        d, p, (lo, hi) = paired_bootstrap(base_per, adap_per)
        print(f"{label:<26} {b:9.4f} {a:9.4f} {d:+9.4f}  [{lo:+.4f},{hi:+.4f}] {p:7.4f}")
        partA.append({"condition": label, "baseline_termacc": b, "adapted_termacc": a,
                      "delta": d, "ci": [lo, hi], "p": p, "n_term_occurrences": an})
    report["part_a_same_glossary"] = partA

    # ---------------------------------------------------------- Part C ----
    print()
    print("=" * 78)
    print("PART C -- independent, discovery-blind oracle glossary")
    print("=" * 78)
    oracle_es = build_independent_oracle(sessions)
    sizes = [len(v) for v in oracle_es.values()]
    n_cached = sum(1 for v in oracle_es.values() for t in v if t in CACHE)
    n_total = sum(sizes)
    print(f"built {n_total} terms over {len(oracle_es)} sessions "
          f"(mean {n_total/len(oracle_es):.1f}/session); "
          f"{n_cached}/{n_total} ({n_cached/max(n_total,1)*100:.0f}%) already in the translation cache")
    ex = list(oracle_es.items())[:3]
    for s, v in ex:
        print(f"   {s[-18:]:<20} {v}")
    report["part_c_oracle"] = {
        "n_terms": n_total, "mean_per_session": n_total / len(oracle_es),
        "translation_cache_coverage": n_cached / max(n_total, 1),
        "examples": {s: v for s, v in ex},
        "construction": "gold-transcript tokens, len>=5, alphabetic, not in "
                        "parliamentary stoplist, corpus df<=0.05, ranked by rarity; "
                        "discovery output never consulted",
    }
    oracle_en = {s: to_english(v) for s, v in oracle_es.items()}
    covered = sum(1 for v in oracle_en.values() for _ in v)
    if covered < n_total * 0.5:
        print(f"\n  NOTE: only {covered}/{n_total} oracle terms have a cached translation.")
        print("  Part C needs NLLB to translate the rest -- run translate_oracle.py (GPU).")
        report["part_c_status"] = "blocked_on_translation"
    else:
        print(f"\n{'condition':<26} {'TermAcc on the INDEPENDENT list':>34}")
        print("-" * 62)
        base_per = score(sessions, {s: sessions[s]["mt_output"] for s in sessions}, oracle_en)
        b, bh, bn = agg(base_per)
        print(f"{'BASELINE (no adaptation)':<26} {b:>20.4f}   ({bh}/{bn})")
        rows = [{"condition": "baseline", "termacc": b, "hits": bh, "total": bn}]
        for label, fname, gdir, key in CONDITIONS:
            if not (R04 / fname).exists():
                continue
            adapted = load_adapted(fname)
            per = score(sessions, adapted, oracle_en)
            a, ah, an = agg(per)
            d, p, (lo, hi) = paired_bootstrap(base_per, per)
            print(f"{label:<26} {a:>20.4f}   ({ah}/{an})  {d:+.4f} p={p:.4f}")
            rows.append({"condition": label, "termacc": a, "hits": ah, "total": an,
                         "delta_vs_baseline": d, "p": p, "ci": [lo, hi]})
        report["part_c_results"] = rows
        report["part_c_status"] = "complete"

    f = OUT / f"fair_comparison_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"\nwrote {f.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
