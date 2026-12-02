"""exp42 -- does the architecture (SUGD discovery + fusion + impact-ranked
MT-side injection at the recommended w=2 operating point) generalize
beyond EPIC's parliamentary interpretation register to a structurally
different corpus: CoVoST 2 (Wang et al.), the standard, widely-used
Spanish-to-English speech-translation benchmark built on Mozilla Common
Voice.

Two axes of difference from EPIC, stated here so the writeup doesn't
imply this is "another EPIC": (1) literal translation of read speech,
not paraphrase-heavy simultaneous interpretation -- TermAcc's exact-string
matching is therefore a cleaner fit here, not an underestimate, unlike on
EPIC; (2) short, mutually unrelated single-sentence utterances (mean 9.6
words) instead of long, continuous, topically coherent sessions, so
TF-IDF's background corpus is the other 125 sampled utterances (the same
leave-one-out convention used for EPIC's sessions) rather than genuinely
related speeches, and the injection budget is 2 grounded candidates per
utterance instead of 6, since a 9-word sentence rarely contains six
genuinely rare words.

Sample: 126 utterances (matching EPIC's evaluation scale exactly), drawn
with a fixed seed (42, the same seed used throughout this codebase) from
the official CoVoST2 es_en test split -- disclosed and reproducible, not
hand-picked. See prepare_sample.py for the sampling code.

Runs, in order: baseline ASR+MT, independent oracle term list (same
construction as EPIC's), live SUGD+TF-IDF+LLM discovery and fusion per
utterance, grounded English term selection, and NLLB logit-level
injection at w=2. Scored on TermAcc (targeted glossary and independent
oracle), COMET-Kiwi, COMET-DA, BLEU, chrF -- identical metrics and
identical code paths to every other experiment in this repo.

    HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub CUDA_VISIBLE_DEVICES=<free> \
        python experiments/exp42_covost2_generalization/run.py
"""

from __future__ import annotations

import json
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from methods.discovery.sugd import sugd  # noqa: E402
from methods.discovery.tfidf.tfidf_extraction import extract_candidates  # noqa: E402
from methods.discovery.llm_proposal.llm_proposal import propose_terms  # noqa: E402
from methods.discovery.fusion import fuse_candidates  # noqa: E402
from methods.cascade.whisper_asr import transcribe  # noqa: E402
from methods.cascade.nllb_mt import translate  # noqa: E402
from methods.injection.nllb_logit_biasing import translate_with_bias  # noqa: E402
from methods.eval.bleu_chrf import corpus_bleu, corpus_chrf  # noqa: E402
from scripts.common.metrics import term_acc  # noqa: E402
from methods.eval.significance import paired_bootstrap_mean  # noqa: E402

import argparse

_ap = argparse.ArgumentParser(add_help=False)
_ap.add_argument("--data-dir", default="data/covost2_sample")
_ap.add_argument("--results-dir", default="experiments/exp42_covost2_generalization/results")
_args, _ = _ap.parse_known_args()

DATA_DIR = REPO / _args.data_dir
RESULTS = REPO / _args.results_dir
DEVICE = "cuda:0"
BUDGET = 2       # grounded candidates injected per utterance (vs. EPIC's 6 -- see module docstring)
WEIGHT = 2.0      # the recommended, validated-safe operating point from exp37
FUSION_TOP_N = 20
N_STOP_CHARS = 5


def norm(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s).casefold())
    return "".join(c for c in s if unicodedata.category(c) != "Mn").strip(".,;:!?¿¡\"'()")


def build_oracle(manifest: list[dict], per_utt_k: int = 2, max_df: float = 0.15) -> dict[str, list[str]]:
    """Independent, discovery-blind term list, same construction as EPIC's
    (exp28.build_independent_oracle): rare-across-the-sample, alphabetic,
    >=5 chars, ranked by rarity. max_df is looser than EPIC's 0.05 because
    this sample is 126 *sentences* rather than 126 multi-minute sessions,
    so the same document-frequency threshold would leave almost nothing.
    """
    df = Counter()
    toks_by_id = {}
    for m in manifest:
        toks = [norm(t) for t in m["sentence_es"].split()]
        toks = [t for t in toks if len(t) >= N_STOP_CHARS and t.isalpha()]
        toks_by_id[m["id"]] = toks
        for t in set(toks):
            df[t] += 1
    n = len(manifest)
    out = {}
    for m in manifest:
        toks = toks_by_id[m["id"]]
        tf = Counter(toks)
        cands = [(df[t] / n, -tf[t], t) for t in set(toks) if df[t] / n <= max_df]
        cands.sort()
        surface = {}
        for w in m["sentence_es"].split():
            surface.setdefault(norm(w), w.strip(".,;:!?¿¡\"'()"))
        out[m["id"]] = [surface.get(t, t) for _, _, t in cands[:per_utt_k]]
    return out


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    manifest = [json.loads(l) for l in (DATA_DIR / "manifest.jsonl").open()]
    print(f"{len(manifest)} utterances (seed=42 sample of the official CoVoST2 es_en test split)")

    ck = RESULTS / ".checkpoint_baseline.json"
    baseline = json.loads(ck.read_text()) if ck.exists() else {}
    t0 = time.time()
    for i, m in enumerate(manifest, 1):
        if m["id"] in baseline:
            continue
        asr_es = transcribe(m["audio_path"], device=DEVICE)  # language="es" is the config default
        mt_en = translate(asr_es, device=DEVICE)
        baseline[m["id"]] = {"asr": asr_es, "mt": mt_en}
        ck.write_text(json.dumps(baseline, ensure_ascii=False))
        if i % 20 == 0 or i == len(manifest):
            print(f"  baseline {i}/{len(manifest)}  {(time.time()-t0)/60:.1f} min", flush=True)

    oracle_es = build_oracle(manifest)
    term_cache_f = RESULTS / ".term_cache.json"
    term_cache = json.loads(term_cache_f.read_text()) if term_cache_f.exists() else {}

    def to_en(term: str) -> str:
        if term not in term_cache:
            term_cache[term] = translate(term, device=DEVICE).strip().rstrip(".").lower()
            term_cache_f.write_text(json.dumps(term_cache, ensure_ascii=False))
        return term_cache[term]

    oracle_en = {sid: [to_en(t) for t in terms] for sid, terms in oracle_es.items()}
    n_oracle = sum(len(v) for v in oracle_en.values())
    print(f"oracle list: {n_oracle} terms across {len(oracle_en)} utterances "
          f"({sum(1 for v in oracle_en.values() if v)} utterances with >=1 term)")

    ck2 = RESULTS / ".checkpoint_discovery_injection.json"
    recs = json.loads(ck2.read_text()) if ck2.exists() else {}
    src_texts = [m["sentence_es"] for m in manifest]  # for TF-IDF background (gold; discovery itself uses ASR)
    t1 = time.time()
    for i, m in enumerate(manifest, 1):
        sid = m["id"]
        if sid in recs:
            continue
        asr_es = baseline[sid]["asr"]
        background = [baseline[o["id"]]["asr"] for o in manifest if o["id"] != sid]

        sugd_cands = sugd.discover(m["audio_path"], device=DEVICE, top_n=FUSION_TOP_N, language="es")
        tfidf_cands = extract_candidates(asr_es, background, top_n=FUSION_TOP_N)
        llm_terms = propose_terms(asr_es, topic="", device=DEVICE)
        fused = fuse_candidates(sugd_cands, tfidf_cands, llm_terms, top_n=FUSION_TOP_N)

        src_toks = set(norm(t) for t in asr_es.split())
        grounded_en = []
        for term, _ in fused:
            if len(grounded_en) >= BUDGET:
                break
            if not all(norm(w) in src_toks for w in str(term).split()):
                continue  # not grounded in this utterance's own ASR transcript
            en = to_en(term)
            if en and en not in grounded_en:
                grounded_en.append(en)

        mt_biased = translate_with_bias(asr_es, grounded_en, uniform_weight=WEIGHT,
                                        device=DEVICE) if grounded_en else baseline[sid]["mt"]
        recs[sid] = {"fused_candidates": [t for t, _ in fused], "grounded_en": grounded_en, "mt_biased": mt_biased}
        ck2.write_text(json.dumps(recs, ensure_ascii=False))
        if i % 10 == 0 or i == len(manifest):
            el = time.time() - t1
            print(f"  discovery+injection {i}/{len(manifest)}  {el/60:.1f} min, "
                  f"~{el/i*(len(manifest)-i)/60:.0f} min left", flush=True)

    # ---- scoring ----
    ref = [m["translation_en"] for m in manifest]
    src = [m["sentence_es"] for m in manifest]
    hyp_before = [baseline[m["id"]]["mt"] for m in manifest]
    hyp_after = [recs[m["id"]]["mt_biased"] for m in manifest]

    def score_termacc(hyps, term_lists):
        h = n = 0
        per = {}
        for m, hyp in zip(manifest, hyps):
            terms = term_lists.get(m["id"], [])
            if not terms:
                per[m["id"]] = (0, 0)
                continue
            r = term_acc([m["translation_en"]], [hyp], terms)
            h += r.hits
            n += r.total
            per[m["id"]] = (r.hits, r.total)
        return (h / n if n else 0.0), h, n, per

    targeted = {m["id"]: recs[m["id"]]["grounded_en"] for m in manifest}
    ta_b, ta_bh, ta_bn, per_b = score_termacc(hyp_before, targeted)
    ta_a, ta_ah, ta_an, per_a = score_termacc(hyp_after, targeted)
    or_b, or_bh, or_bn, oper_b = score_termacc(hyp_before, oracle_en)
    or_a, or_ah, or_an, oper_a = score_termacc(hyp_after, oracle_en)

    from methods.eval.comet_kiwi import corpus_comet_kiwi
    from methods.eval.comet_da import corpus_comet_da
    kiwi_b = corpus_comet_kiwi(src, hyp_before, normalize=False, gpus=1, device=DEVICE)["segment_scores"]
    kiwi_a = corpus_comet_kiwi(src, hyp_after, normalize=False, gpus=1, device=DEVICE)["segment_scores"]
    da_b = corpus_comet_da(src, ref, hyp_before, normalize=False, gpus=1)["segment_scores"]
    da_a = corpus_comet_da(src, ref, hyp_after, normalize=False, gpus=1)["segment_scores"]

    def pb(a, b):
        s = paired_bootstrap_mean(a, b)
        return s["delta"], s["p_value"]

    kiwi_d, kiwi_p = pb(kiwi_a, kiwi_b)
    da_d, da_p = pb(da_a, da_b)

    def ta_bootstrap(pa, pb_):
        import random
        rng = random.Random(42)
        keys = [k for k in pa if pa[k][1] > 0 or pb_[k][1] > 0]
        # paired bootstrap over utterance ids, aggregating hits/totals per resample
        def total(d, ks):
            h = sum(d[k][0] for k in ks); n = sum(d[k][1] for k in ks)
            return h / n if n else 0.0
        obs = total(pb_, keys) - total(pa, keys)
        deltas = []
        for _ in range(10000):
            s = [keys[rng.randrange(len(keys))] for _ in keys]
            deltas.append(total(pb_, s) - total(pa, s))
        deltas.sort()
        p = (2 * sum(1 for d in deltas if d <= 0) / 10000) if obs >= 0 else (2 * sum(1 for d in deltas if d >= 0) / 10000)
        return obs, min(p, 1.0)

    ta_delta, ta_p = ta_bootstrap(per_b, per_a)
    or_delta, or_p = ta_bootstrap(oper_b, oper_a)

    report = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "n": len(manifest), "budget": BUDGET, "weight": WEIGHT,
        "targeted_termacc": {"before": ta_b, "after": ta_a, "hits_before": ta_bh, "hits_after": ta_ah,
                             "total": ta_bn, "delta": ta_delta, "p": ta_p},
        "independent_oracle_termacc": {"before": or_b, "after": or_a, "total": or_bn,
                                       "delta": or_delta, "p": or_p},
        "comet_kiwi": {"before": sum(kiwi_b) / len(kiwi_b), "after": sum(kiwi_a) / len(kiwi_a),
                      "delta": kiwi_d, "p": kiwi_p},
        "comet_da": {"before": sum(da_b) / len(da_b), "after": sum(da_a) / len(da_a), "delta": da_d, "p": da_p},
        "bleu": {"before": corpus_bleu(ref, hyp_before, normalize=False), "after": corpus_bleu(ref, hyp_after, normalize=False)},
        "chrf": {"before": corpus_chrf(ref, hyp_before, normalize=False), "after": corpus_chrf(ref, hyp_after, normalize=False)},
    }
    print("\n" + json.dumps(report, indent=1))
    f = RESULTS / f"covost2_generalization_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {f.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
