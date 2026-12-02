"""exp66 -- second language pair: Italian->English on EPIC v2.0 (review 6476 W1/Q7).

EPIC v2.0 is trilingual. Its Italian-source speeches with an English
interpretation give a second language pair with the same setting as the paper:
European Parliament speech, professional simultaneous interpretation as the
only reference, no glossary.

Everything is the paper's deployable recommended setting (Table 3), with only
the language switched and nothing re-tuned:
  ASR      faster-whisper large-v3, language "it", beam 5
  SUGD     N=5, T=0.7, Italian stopword list, top 20
  LLM      Qwen2.5-1.5B, same prompt with "Italian" for "Spanish", on the ASR
           transcript + EPIC agenda title
  fusion   RRF(SUGD, LLM), six highest candidates present in the ASR transcript,
           English target from an isolated NLLB ita->eng translation
  MT       NLLB-200-3.3B ita_Latn->eng_Latn, unbiased vs biased at w=2
Independent list: built from the gold Italian transcripts by the same rule as
the Spanish one (six rarest per session, >=5 chars, doc freq <= 5%,
parliamentary formulas removed), English forms by isolated NLLB translation.
Also reported: Table-1-style unadapted cascade metrics, and the share of
independent-list occurrences Whisper already transcribes (the "where" question).

    HF_HUB_CACHE=/mnt/thau08a/aguragain/hf_cache/hub CUDA_VISIBLE_DEVICES=0 \
        venv/bin/python experiments/exp66_italian_english/run.py
"""

from __future__ import annotations

import argparse
import collections
import functools
import importlib.util
import json
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import methods.cascade.nllb_mt as nllb_mt  # noqa: E402
import methods.injection.nllb_logit_biasing as nllb_bias  # noqa: E402
import methods.discovery.sugd.sugd as sugd  # noqa: E402
import methods.discovery.llm_proposal.llm_proposal as llm_prop  # noqa: E402

# switch the language before any model or tokenizer is loaded
nllb_mt.SRC_LANG = "ita_Latn"
nllb_bias.SRC_LANG = "ita_Latn"
llm_prop._PROMPT_TEMPLATE = llm_prop._PROMPT_TEMPLATE.replace("Spanish", "Italian")
sugd._load_model = functools.lru_cache(maxsize=1)(sugd._load_model)

from methods.cascade.whisper_asr import WhisperDecodeConfig, transcribe  # noqa: E402
from methods.discovery.fusion import reciprocal_rank_fusion  # noqa: E402
from methods.eval.normalization import normalize_epic_transcript  # noqa: E402
from methods.graph.term_graph import _tokens  # noqa: E402

OUT = REPO / "experiments/exp66_italian_english/results"
META = REPO / "datasets/extracted/04_metadata_v2.0/EPIC_v2.0_metadata.json"
TRANS = REPO / "datasets/extracted/05_transcripts_v2.0"
RECS = REPO / "datasets/extracted/06_recordings_v2.0"
DEVICE, WEIGHT, BUDGET = "cuda:0", 2.0, 6

STOP_IT = set("""il lo la i gli le un uno una di del dello della dei degli delle a al allo alla ai agli alle da dal
dallo dalla dai dagli dalle in nel nello nella nei negli nelle con su sul sullo sulla sui sugli sulle per tra fra
e ed o ma se che chi cui non come anche piu molto poco questo questa questi queste quello quella quelli quelle
sono sia siamo essere stato stata stati hanno abbiamo avere fare fatto deve devono puo possono vorrei voglio
credo dire detto tutto tutti tutta tutte altro altra altri altre ogni oggi qui ora cosi bene modo parte punto
caso volta anno anni giorno grazie signor signora signori presidente presidenza commissione commissario
parlamento europeo europea europei europee unione relazione relatore relatrice onorevole onorevoli colleghi
consiglio gruppo parola dibattito votazione seduta""".split())
STOP_IT_SUGD = STOP_IT | set("""del della perche quindi dunque allora pero gia ancora sempre mai dove quando
quanto proprio stesso stessa nostro nostra nostri nostre vostro loro mio suo sua suoi""".split())
sugd._STOPWORDS_BY_LANG["it"] = STOP_IT_SUGD


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E34 = _load("exp34_run", REPO / "experiments/exp34_headline_quality_oracle/run.py")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s).casefold())
    return "".join(c for c in s if unicodedata.category(c) != "Mn").strip(".,;:!?\"'()«»")


def find(directory: Path, name: str) -> Path | None:
    m = list(directory.rglob(name)) if name else []
    return m[0] if m else None


def build_manifest() -> list[dict]:
    meta = json.loads(META.read_text())
    langs = lambda v: tuple(v) if isinstance(v, list) else (v,)
    targets = collections.defaultdict(list)
    for t in meta["targetText"]:
        targets[t["source_text_id"]].append(t)
    pairs, seen = [], set()
    for s in meta["sourceText"]:
        if langs(s["source_language"]) != ("ita",):
            continue
        for t in targets.get(s["source_text_id"], []):
            if langs(t["target_language"]) != ("eng",) or t["target_text_id"] in seen:
                continue
            seen.add(t["target_text_id"])
            st, sm = find(TRANS, s["transcript_file_name"]), find(RECS, s["media_file_name"])
            tt = find(TRANS, t["transcript_file_name"])
            if st and sm and tt:
                pairs.append({"source_text_id": s["source_text_id"], "specific_topic": s.get("specific_topic"),
                              "source_transcript_file": str(st), "source_media_file": str(sm),
                              "target_transcript_file": str(tt)})
            break  # one interpretation per speech, as for Spanish
    return pairs


def en(term: str, cache: dict) -> str:
    if term not in cache:
        cache[term] = nllb_mt.translate(term, device=DEVICE).strip().rstrip(".")
    return cache[term]


def independent_list(sessions: dict, k: int = 6, max_df: float = 0.05) -> dict[str, list[str]]:
    df, toks_by = collections.Counter(), {}
    for s, d in sessions.items():
        toks = [norm(t) for t in d["source"].split()]
        toks = [t for t in toks if len(t) >= 5 and t.isalpha() and t not in STOP_IT]
        toks_by[s] = toks
        df.update(set(toks))
    n = len(sessions)
    out = {}
    for s, toks in toks_by.items():
        tf = collections.Counter(toks)
        c = sorted((df[t] / n, -tf[t], t) for t in set(toks) if df[t] / n <= max_df)
        out[s] = [t for _, _, t in c[:k]]
    return out


def run_session(p: dict, cache: dict) -> dict:
    audio = p["source_media_file"]
    asr = transcribe(audio, config=WhisperDecodeConfig(language="it"), device=DEVICE)
    words = [c.word for c in sugd.discover(audio, device=DEVICE, top_n=20, language="it")]
    llm = llm_prop.propose_terms(asr, topic=p.get("specific_topic") or "", device=DEVICE)
    fused = [t for t, _ in reciprocal_rank_fusion({"sugd": words, "llm": list(llm)})[:30]]
    src = set(_tokens(asr))
    terms = []
    for t in fused:
        toks = _tokens(t)
        if toks and all(x in src for x in toks):
            e = en(t, cache)
            if e and e not in [x for _, x in terms]:
                terms.append((t, e))
        if len(terms) >= BUDGET:
            break
    mt = nllb_mt.translate(asr, device=DEVICE)
    mt_bias = nllb_bias.translate_with_bias(asr, [e for _, e in terms], uniform_weight=WEIGHT,
                                            device=DEVICE) if terms else mt
    return {"asr": asr, "sugd": words, "llm": list(llm), "terms": terms, "mt": mt, "mt_bias": mt_bias}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = build_manifest()[:args.limit] if args.limit else build_manifest()
    (OUT / "it_en_pairs.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs))
    print(f"{len(pairs)} Italian->English pairs", flush=True)

    cache_f = OUT / "term_translations_it_en.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    ck = OUT / ".checkpoint.json"
    recs = json.loads(ck.read_text()) if ck.exists() else {}
    if not args.score_only:
        for i, p in enumerate(pairs, 1):
            sid = p["source_text_id"]
            if sid in recs:
                continue
            recs[sid] = run_session(p, cache)
            ck.write_text(json.dumps(recs, ensure_ascii=False))
            cache_f.write_text(json.dumps(cache, ensure_ascii=False))
            print(f"[{i}/{len(pairs)}] {sid} terms={[t for t, _ in recs[sid]['terms']]}", flush=True)

    sessions = {}
    for p in pairs:
        if p["source_text_id"] in recs:
            sessions[p["source_text_id"]] = {
                "source": normalize_epic_transcript(Path(p["source_transcript_file"]).read_text(encoding="utf-8")),
                "reference": normalize_epic_transcript(Path(p["target_transcript_file"]).read_text(encoding="utf-8")),
            }
    indep_it = independent_list(sessions)
    oracle = {s: [e for e in (en(t, cache) for t in v) if e] for s, v in indep_it.items()}
    cache_f.write_text(json.dumps(cache, ensure_ascii=False))

    # where are independent-list terms lost? share of gold occurrences Whisper transcribes
    gold_occ = asr_occ = 0
    for s, v in indep_it.items():
        g = collections.Counter(norm(t) for t in sessions[s]["source"].split())
        a = collections.Counter(norm(t) for t in recs[s]["asr"].split())
        for t in v:
            gold_occ += g[t]
            asr_occ += min(g[t], a[t])

    targeted = {s: [e for _, e in recs[s]["terms"]] for s in sessions}
    conds = {"nllb": {s: recs[s]["mt"] for s in sessions}, "nllb+bias": {s: recs[s]["mt_bias"] for s in sessions}}
    res = E34.score_conditions(sessions, conds, "nllb", targeted, oracle)
    E34.print_table("Italian->English, EPIC v2.0, large-v3, ASR-grounded six terms, w=2", res, "nllb")
    print(f"independent-list occurrences transcribed by Whisper: {asr_occ}/{gold_occ} = {asr_occ / max(gold_occ, 1):.3f}")
    f = OUT / f"it_en_{datetime.now():%Y-%m-%d_%H-%M-%S}.json"
    f.write_text(json.dumps({"generated": datetime.now().isoformat(timespec="seconds"), "n_sessions": len(sessions),
                             "audio_hours": None, "asr_recall_independent": asr_occ / max(gold_occ, 1),
                             "independent_it": indep_it, "independent_en": oracle, **res}, indent=1, ensure_ascii=False))
    print("wrote", f.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
