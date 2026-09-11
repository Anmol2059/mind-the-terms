"""exp30 -- Dual-Sided Counterfactual-Gated Injection (DS-CGI).

The architecture, and why it's new
-----------------------------------
Chapter 6's dynamic policy routes each glossary term to prompt- or
logit-level biasing based on a score measured entirely on the ASR
(Whisper) side. exp27 tried the same idea more directly (a counterfactual
utility term C = max(0, P_biased - P_unbiased), computed by an extra
Whisper decode) and found it flat -- no downstream gain.

exp29 (2026-09-01) explains why: end-to-end, ASR-side logit biasing alone
is statistically indistinguishable from doing nothing (delta +0.005 to
-0.003, both n.s.), while biasing NLLB's decoder toward the SAME glossary
terms produces a large, highly significant gain (+5.9 to +7.4 points,
p<0.0001 on whisper-small/base). Every routing decision this thesis has
ever made -- Ch.6's dynamic policy, exp27's utility gate -- was gating the
side of the pipeline that turns out not to matter much. This experiment
is the first one to gate the side that does.

Design
------
For each of a session's top-6 grounded candidate terms, compute a
counterfactual MT-side utility C_mt(t): locate the ASR sentence most
likely to contain the term (matched via sentence index correspondence
between source and ASR text -- an approximation, stated as such), decode
that ONE sentence twice with `methods.injection.nllb_scored_decode`, once
unbiased and once with only THIS term biased, and take
C_mt(t) = max(0, P_biased(t) - P_unbiased(t)).

Three conditions compared, all decoding through
methods.injection.nllb_logit_biasing over the FULL session ASR text
(identical mechanism/weight to exp29, so results are directly comparable):

  none      no MT-side bias at all (= exp29's asr0_mt0, reused, not
            redecoded)
  blanket   bias all 6 candidates unconditionally (= exp29's asr0_mt1,
            reused, not redecoded)
  gated     bias ONLY candidates whose C_mt(t) > 0 (this experiment's own
            contribution -- new decodes)

The question this answers: does the (much cheaper, much safer -- see
Ch.6 S6.2.3's over-biasing failure mode) gated policy recover most of
blanket biasing's gain by touching fewer terms, or does blind blanket
biasing actually work BECAUSE it isn't selective?

Reuses exp29's cached asr0_mt0 / asr0_mt1 translations directly (no
re-decoding for those two conditions); only the per-term probes and the
gated full-session decode are new compute.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from methods.injection.nllb_logit_biasing import translate_with_bias, translate_with_scoped_bias  # noqa: E402
from methods.cascade.nllb_mt import translate as translate_plain  # noqa: E402
from methods.injection.nllb_scored_decode import translate_sentence_scored  # noqa: E402
from methods.eval.normalization import normalize_epic_transcript  # noqa: E402
from scripts.common.metrics import term_acc  # noqa: E402

RESULTS_DIR = REPO / "experiments/exp30_counterfactual_dual_gate/results"
EXP29_DIR = REPO / "experiments/exp29_nllb_side_injection/results"
BASE01 = REPO / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
GLOSSARY_ROOT = REPO / "data/glossaries/discovered"
TERM_CACHE = REPO / "data/cache/term_translations_es_en.json"
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
MT_WEIGHT = 4.0
SCALED_BETA = 9.1   # calibrated so C at the empirical p75 (0.44) maps to ~4.0
SCALED_CAP = 8.0    # 2x blanket's flat weight; Ch.6 S6.2.3 documents real
                    # decode collapse at high uniform logit-bias weight
N_BOOT = 10000
SEED = 42


def load_refs():
    out = {}
    for line in BASE01.open():
        if line.strip():
            d = json.loads(line)
            out[d["source_text_id"]] = {"source": d["source_normalized"], "ref": d["reference_normalized"]}
    return out


INJECT_DIR = REPO / "experiments/exp04_injection_ablation/results"


def load_asr_baseline(model_tag, glossary):
    """The unbiased ASR text exp29's asr0_mt0/asr0_mt1 arms both decoded
    from -- the same checkpoint exp29 itself reads (see exp29/run.py's
    load_asr_checkpoint), so this experiment's decodes start from exactly
    the same source text as the conditions it is being compared against."""
    f = INJECT_DIR / f".checkpoint_inject_{model_tag}_{glossary}.json"
    if not f.exists():
        raise FileNotFoundError(f"no ASR checkpoint for {model_tag}/{glossary}: {f}")
    recs = json.loads(f.read_text())
    return {r["source_text_id"]: r["baseline"]["asr"] for r in recs}


def glossary_terms_es_en(sid, glossary, cache, k=6):
    f = GLOSSARY_ROOT / glossary / f"{sid}.json"
    if not f.exists():
        return []
    key = "word" if glossary == "sugd" else "term"
    out = []
    for c in json.loads(f.read_text()).get("candidates", []):
        t = c.get(key) or c.get("term") or c.get("word")
        if t and t in cache:
            en = cache[t]
            if en not in [o[1] for o in out]:
                out.append((t, en))
        if len(out) >= k:
            break
    return out


def candidate_sentences(term_es, source_text, asr_sentences):
    """ASR sentences worth probing for this term.

    EPIC's gold source transcript (source_normalized) carries NO sentence
    punctuation at all -- confirmed directly: it is one continuous string,
    so splitting it on '.!?' the same way the ASR text is split always
    yields exactly one "sentence" containing the whole transcript. An
    index-correspondence approach (find the source sentence, use the same
    index into the ASR list) therefore always resolves to source sentence
    0 and silently mislocates every term after the first few words -- this
    was caught by direct smoke test (every C-score coming back exactly
    0.0 on real data) before it could contaminate any real result.

    Fix: use the term's WORD-OFFSET fraction into the (unpunctuated)
    source transcript as a proportional position into the ASR sentence
    list, then probe a small window (that sentence plus its neighbours)
    rather than trusting a single index -- cheap (<=3 sentence probes/term)
    and robust to ASR splitting sentences differently than the source.
    """
    if not asr_sentences:
        return []
    from methods.graph.term_graph import _tokens
    words = source_text.split()
    tt = set(_tokens(term_es))
    pos = None
    for i, w in enumerate(words):
        if _tokens(w) and set(_tokens(w)) & tt:
            pos = i
            break
    frac = (pos / max(len(words) - 1, 1)) if pos is not None else 0.5
    idx = min(int(frac * len(asr_sentences)), len(asr_sentences) - 1)
    window = sorted({max(0, idx - 1), idx, min(len(asr_sentences) - 1, idx + 1)})
    return [asr_sentences[i] for i in window]


def paired_bootstrap(pa, pb, n_boot=N_BOOT, seed=SEED):
    rng = random.Random(seed)
    keys = [k for k in pa if pa[k][1] > 0 or pb[k][1] > 0]
    if not keys:
        return 0.0, 1.0, (0.0, 0.0)
    def agg(p, ks):
        h = sum(p[k][0] for k in ks); n = sum(p[k][1] for k in ks)
        return h / n if n else 0.0
    obs = agg(pb, keys) - agg(pa, keys)
    d = []
    for _ in range(n_boot):
        s = [keys[rng.randrange(len(keys))] for _ in keys]
        d.append(agg(pb, s) - agg(pa, s))
    d.sort()
    p = (2 * sum(1 for x in d if x <= 0) / n_boot) if obs >= 0 \
        else (2 * sum(1 for x in d if x >= 0) / n_boot)
    return obs, min(p, 1.0), (d[int(.025 * n_boot)], d[int(.975 * n_boot)])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-tag", required=True, help="whisper-large-v3, whisper-small, whisper-base")
    ap.add_argument("--glossary", default="fused_sugd_llm")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--scaled", action="store_true",
                    help="scale bias weight by measured C instead of a flat "
                         "weight for every gated term (same C>0 eligibility) "
                         "-- RETIRED, see nllb_scored_decode collapse note")
    ap.add_argument("--scoped", action="store_true",
                    help="bias each sentence ONLY with the terms located in "
                         "it, instead of every gated term applied session-"
                         "wide (the collapse-cause fix)")
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args()
    mode_tag = "scaled" if args.scaled else ("scoped" if args.scoped else "binary")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.checkpoint is None:
        args.checkpoint = RESULTS_DIR / f".checkpoint_{args.model_tag}_{args.glossary}_{mode_tag}.json"

    refs = load_refs()
    asr_by_sid = load_asr_baseline(args.model_tag, args.glossary)
    cache = json.loads(TERM_CACHE.read_text())
    sids = sorted(set(refs) & set(asr_by_sid))
    if args.limit:
        sids = sids[: args.limit]

    records, done = [], set()
    if args.checkpoint.exists():
        records = json.loads(args.checkpoint.read_text())
        done = {r["source_text_id"] for r in records}
        print(f"resuming: {len(done)} done", flush=True)

    print(f"exp30: model={args.model_tag} glossary={args.glossary} {len(sids)} sessions", flush=True)
    t0 = time.time()
    for i, sid in enumerate(sids, 1):
        if sid in done:
            continue
        asr_text_real = asr_by_sid[sid]
        source_text = refs[sid]["source"]
        reference = refs[sid]["ref"]

        terms = glossary_terms_es_en(sid, args.glossary, cache)
        if not terms:
            records.append({"source_text_id": sid, "n_terms": 0, "skipped": True})
            args.checkpoint.write_text(json.dumps(records))
            continue

        try:
            asr_sentences = [s for s in _SENT_SPLIT.split(asr_text_real.strip()) if s.strip()] or [asr_text_real]
            source_sentences = [s for s in _SENT_SPLIT.split(source_text.strip()) if s.strip()] or [source_text]

            def _norm(w):
                import unicodedata
                w = unicodedata.normalize("NFD", w.casefold())
                return "".join(c for c in w if unicodedata.category(c) != "Mn").strip(".,;:!?¿¡\"'()")

            gated_terms = []
            gated_term_es = []
            gated_weights = []
            c_scores = {}
            for term_es, term_en in terms:
                cands = candidate_sentences(term_es, source_text, asr_sentences)
                if not cands:
                    c_scores[term_en] = 0.0
                    continue
                # match on the full multi-word term where possible, so
                # "the copenhagen criteria" isn't reduced to matching "the"
                target_toks = [_norm(w) for w in term_en.split() if _norm(w)]
                nt = target_toks[-1] if target_toks else ""  # last word: least likely to be a stopword
                best_p_b, best_p_u = 0.0, 0.0
                for sent in cands:
                    unb = translate_sentence_scored(sent, bias_term=None, device=args.device)
                    bia = translate_sentence_scored(sent, bias_term=term_en, weight=MT_WEIGHT, device=args.device)
                    p_u = max((p for w, p in unb if _norm(w) == nt), default=0.0)
                    p_b = max((p for w, p in bia if _norm(w) == nt), default=0.0)
                    if p_b > best_p_b:
                        best_p_b, best_p_u = p_b, p_u
                c = max(0.0, best_p_b - best_p_u)
                c_scores[term_en] = round(c, 4)
                if c > 0:
                    gated_terms.append(term_en)
                    gated_term_es.append(term_es)
                    gated_weights.append(min(SCALED_CAP, SCALED_BETA * c) if args.scaled else MT_WEIGHT)

            if args.scoped and gated_terms:
                # localise each gated term to its sentence index (same window
                # search as the probe, but keep only the single best sentence
                # per term this time -- injection, not measurement, needs one
                # target, not a set of candidates)
                per_sent_terms = [[] for _ in asr_sentences]
                for term_en, term_es in zip(gated_terms, gated_term_es):
                    cands = candidate_sentences(term_es, source_text, asr_sentences)
                    if not cands:
                        continue
                    best_idx = asr_sentences.index(cands[0]) if cands[0] in asr_sentences else 0
                    per_sent_terms[best_idx].append((term_en, MT_WEIGHT))
                gated_mt = translate_with_scoped_bias(asr_sentences, per_sent_terms, device=args.device)
            else:
                gated_mt = (translate_with_bias(asr_text_real, gated_terms,
                                                weights=gated_weights if args.scaled else None,
                                                uniform_weight=MT_WEIGHT, device=args.device)
                           if gated_terms else translate_plain(asr_text_real, device=args.device))

            en_terms_all = [t[1] for t in terms]
            refn = normalize_epic_transcript(reference)
            def score(hyp):
                r = term_acc([refn], [normalize_epic_transcript(hyp)], en_terms_all)
                return r.hits, r.total

            gh, gn = score(gated_mt)
            records.append({
                "source_text_id": sid, "n_terms": len(terms),
                "n_gated": len(gated_terms), "c_scores": c_scores,
                "gated_weights": [round(w, 2) for w in gated_weights],
                "gated": {"mt": gated_mt, "hits": gh, "total": gn},
            })
        except Exception as e:
            print(f"  ! {sid}: {e}", flush=True)
            continue

        args.checkpoint.write_text(json.dumps(records))
        if i % 5 == 0:
            print(f"  {i}/{len(sids)}  {(time.time()-t0)/60:.1f} min", flush=True)

    # ------------------------------------------------------------------ agg
    per_gated = {r["source_text_id"]: (r["gated"]["hits"], r["gated"]["total"])
                for r in records if not r.get("skipped")}

    def tot(per):
        h = sum(v[0] for v in per.values()); n = sum(v[1] for v in per.values())
        return (h / n if n else 0.0), h, n

    g, gh, gn = tot(per_gated)
    avg_gated = sum(r.get("n_gated", 0) for r in records if not r.get("skipped")) / max(len(per_gated), 1)
    avg_total = sum(r.get("n_terms", 0) for r in records if not r.get("skipped")) / max(len(per_gated), 1)

    out = {"model_tag": args.model_tag, "glossary": args.glossary, "mode": mode_tag,
          "n_sessions": len(per_gated),
          "gated_term_acc": g, "gated_hits": gh, "gated_total": gn,
          "avg_terms_gated_in": round(avg_gated, 2), "avg_terms_available": round(avg_total, 2)}

    print(f"\ngated TermAcc: {g:.4f} ({gh}/{gn}), avg {avg_gated:.1f}/{avg_total:.1f} terms actually biased")
    print("Compare against exp29's asr0_mt0 (none) and asr0_mt1 (blanket) for the same model/glossary.")

    f = RESULTS_DIR / f"gated_{mode_tag}_{args.model_tag}_{args.glossary}_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"wrote {f.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
