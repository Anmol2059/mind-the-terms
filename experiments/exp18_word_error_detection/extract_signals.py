"""exp18: word-level ASR error detection for interpreting-domain speech --
extracting and comparing multiple confidence signals on the same words.

Motivation, and how this differs from everything else in this thesis
----------------------------------------------------------------------
Every discovery method in this thesis (SUGD, TF-IDF, LLM-proposal,
round-trip, acoustic confusability) is ultimately a heuristic for the same
underlying question: WHICH WORDS DID THE ASR PROBABLY GET WRONG. But they
have never been evaluated as error detectors on a common footing --
each was validated only through its downstream effect on injection.

This experiment builds the missing common benchmark: for every word
Whisper produces on all 126 EPIC sessions, extract four independent
confidence signals from the SAME decode, label each word correct/incorrect
against EPIC's gold Spanish transcript, and evaluate each signal (and
their combination) as a word-level error detector with standard
detection metrics (AUC, precision-recall), cross-validated by session.

The four signals, chosen because each reads a genuinely different part of
the model:
  1. decoder_entropy     -- entropy of the output token distribution
                            (what SUGD's first signal reads)
  2. neg_log_prob        -- negative log of the chosen token's probability;
                            the standard softmax-confidence baseline
  3. attention_entropy   -- entropy of decoder->encoder cross-attention over
                            audio frames (exp16's "acoustic confusability";
                            reads WHERE in the audio the model looked, not
                            how sure it was about the token)
  4. sample_disagreement -- fraction of 5 temperature-sampled re-decodes
                            that disagree at this word (SUGD's second signal)

Prior art, checked before claiming novelty
-------------------------------------------
Li, Sell & Hermansky, "Performance Monitoring for End-to-End Speech
Recognition" (Interspeech 2019) already compared decoder-posterior and
attention-probability features for ASR performance monitoring, and found
decoder-level features more informative than attention-level ones. This
experiment is NOT claiming that comparison as novel. What is not covered
by that work, and is the actual question here: (a) word-level rather than
utterance-level granularity, (b) on interpreting-domain spontaneous
parliamentary speech rather than read/broadcast corpora, and (c) whether
these signals are COMPLEMENTARY -- i.e. does combining them detect errors
better than the best individual signal, which matters directly for
glossary discovery and is not answered by ranking them individually.

Whisper is frozen; nothing is trained here. The combination model in the
evaluation step is a small logistic regression over these four features,
cross-validated by session (see evaluate.py).

Chunking: 30s windows, concatenated -- the same fix applied everywhere
else in this repo, since a plain generate() on longer audio silently
truncates to Whisper's native window.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import unicodedata
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

DEFAULT_MODEL = "openai/whisper-large-v3"
CHUNK_SEC = 30
N_SAMPLES = 5
TEMPERATURE = 0.7  # same as SUGD's calibration

BASELINE_FILE = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
RESULTS_DIR = REPO_ROOT / "experiments/exp18_word_error_detection/results"

_MANIFEST: dict[str, str] | None = None


def audio_path(sid: str) -> str:
    global _MANIFEST
    if _MANIFEST is None:
        pairs = [json.loads(l) for l in (REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl").open()]
        _MANIFEST = {p["source_text_id"]: p["source_media_file"] for p in pairs}
    return _MANIFEST[sid]


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.casefold())
    return "".join(c for c in s if unicodedata.category(c) != "Mn").strip(".,;:!?¿¡\"'()")


def _load_model(device: str, model_name: str = DEFAULT_MODEL):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(model_name)
    # eager: the only backend that returns cross-attentions (sdpa silently
    # yields None -- see methods/discovery/acoustic/acoustic_confusability.py)
    model = WhisperForConditionalGeneration.from_pretrained(
        model_name, dtype=torch.float16, attn_implementation="eager")
    model.to(device)
    model.eval()
    return processor, model


def _load_audio(p: str, sr: int = 16000):
    import librosa
    y, _ = librosa.load(p, sr=sr, mono=True)
    return y


def _group_words_multifeature(token_ids, token_strs, feats_per_token, tokenizer):
    """Group BPE tokens into words, averaging each feature over the word's tokens.

    Same 'Ġ' word-start convention and decode-by-token-id approach as
    `methods.discovery.sugd.sugd._group_tokens_into_words` (which must decode
    ids rather than concatenate token strings, or multi-byte characters like
    'ñ' split across a token boundary produce mojibake).
    """
    words = []
    cur_ids, cur_feats = [], []

    def flush():
        if not cur_ids:
            return
        text = tokenizer.decode(cur_ids, skip_special_tokens=True).strip()
        if text:
            agg = {k: sum(f[k] for f in cur_feats) / len(cur_feats) for k in cur_feats[0]}
            words.append((text, agg))

    for tid, tok, f in zip(token_ids, token_strs, feats_per_token):
        if tok.startswith("<|"):
            continue
        if (tok.startswith("Ġ") or tok.startswith(" ")) and cur_ids:
            flush()
            cur_ids, cur_feats = [], []
        cur_ids.append(tid)
        cur_feats.append(f)
    flush()
    return words


def process_chunk(chunk, processor, model, device: str):
    """Greedy decode one 30s chunk, returning [(word, {feature: value}), ...]."""
    import torch

    inputs = processor(chunk, sampling_rate=16000, return_tensors="pt").to(device)
    inputs["input_features"] = inputs["input_features"].to(torch.float16)

    with torch.no_grad():
        out = model.generate(
            **inputs, language="es", task="transcribe",
            do_sample=False, num_beams=1,
            output_scores=True, output_attentions=True,
            return_dict_in_generate=True, max_new_tokens=440,
        )

    seq = out.sequences[0]
    # With num_beams=1 the generated ids follow the forced prefix; out.scores
    # has one entry per generated step, aligned to the LAST len(scores) ids.
    n_steps = len(out.scores)
    gen_ids = seq[-n_steps:].tolist() if n_steps <= len(seq) else seq.tolist()

    feats = []
    for i, step_logits in enumerate(out.scores):
        probs = torch.softmax(step_logits[0].float(), dim=-1)
        ent = -(probs * probs.clamp_min(1e-12).log()).sum().item()
        chosen = gen_ids[i] if i < len(gen_ids) else int(probs.argmax())
        p_chosen = probs[chosen].clamp_min(1e-12).item()
        # attention entropy for this step, averaged over layers+heads
        step_attn = out.cross_attentions[i]
        stacked = torch.stack([layer[0, :, 0, :] for layer in step_attn])
        dist = stacked.mean(dim=(0, 1)).float()
        dist = dist / dist.sum().clamp_min(1e-9)
        a_ent = -(dist * dist.clamp_min(1e-12).log()).sum()
        a_ent = (a_ent / torch.log(torch.tensor(float(dist.shape[0])))).item()
        feats.append({"decoder_entropy": ent, "neg_log_prob": -torch.tensor(p_chosen).log().item(),
                      "attention_entropy": a_ent})

    n = min(len(gen_ids), len(feats))
    toks = processor.tokenizer.convert_ids_to_tokens(gen_ids[:n])
    return _group_words_multifeature(gen_ids[:n], toks, feats[:n], processor.tokenizer)


def sample_chunk_texts(chunk, processor, model, device: str, n: int):
    import torch
    inputs = processor(chunk, sampling_rate=16000, return_tensors="pt").to(device)
    inputs["input_features"] = inputs["input_features"].to(torch.float16)
    texts = []
    for _ in range(n):
        with torch.no_grad():
            out = model.generate(**inputs, language="es", task="transcribe",
                                 do_sample=True, temperature=TEMPERATURE, max_new_tokens=440)
        texts.append(processor.batch_decode(out, skip_special_tokens=True)[0].strip())
    return texts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="Whisper checkpoint. Used for the cross-model generalization check "
                         "(does the decoder-entropy detector hold on a weaker ASR model?).")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.checkpoint is None:
        sfx = f"_shard{args.shard}of{args.num_shards}" if args.num_shards > 1 else ""
        tag = "" if args.model == DEFAULT_MODEL else "_" + args.model.split("/")[-1]
        args.checkpoint = RESULTS_DIR / f".checkpoint_signals{tag}{sfx}.json"

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    def log(m):
        print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

    base = [json.loads(l) for l in BASELINE_FILE.open()]
    if args.limit:
        base = base[: args.limit]
    base = [b for i, b in enumerate(base) if i % args.num_shards == args.shard]
    log(f"exp18 signal extraction [{args.model}]: shard {args.shard}/{args.num_shards}, {len(base)} sessions")

    processor, model = _load_model(args.device, args.model)

    records = []
    done = set()
    if args.checkpoint.exists():
        records = json.loads(args.checkpoint.read_text())
        done = {r["source_text_id"] for r in records}
        log(f"Resuming: {len(done)} done")

    t0, n = time.time(), 0
    for i, b in enumerate(base, 1):
        sid = b["source_text_id"]
        if sid in done:
            continue
        audio = _load_audio(audio_path(sid))
        chunk_len = CHUNK_SEC * 16000
        chunks = [audio[k:k + chunk_len] for k in range(0, len(audio), chunk_len)] or [audio]

        all_words = []
        for ch in chunks:
            if len(ch) == 0:
                continue
            words = process_chunk(ch, processor, model, args.device)
            greedy_strs = [w for w, _ in words]
            samples = sample_chunk_texts(ch, processor, model, args.device, N_SAMPLES)
            # per-word disagreement, same difflib convention as SUGD
            dis = [0] * len(greedy_strs)
            for st in samples:
                sw = st.split()
                m = SequenceMatcher(a=greedy_strs, b=sw, autojunk=False)
                matched = set()
                for tag, i1, i2, _j1, _j2 in m.get_opcodes():
                    if tag == "equal":
                        matched.update(range(i1, i2))
                for k in range(len(greedy_strs)):
                    if k not in matched:
                        dis[k] += 1
            for (w, f), d in zip(words, dis):
                f = dict(f)
                f["sample_disagreement"] = d / max(len(samples), 1)
                all_words.append((w, f))

        gold = [_norm(w) for w in b["source_normalized"].split()]
        hyp = [_norm(w) for w, _ in all_words]
        m = SequenceMatcher(a=gold, b=hyp, autojunk=False)
        correct = [False] * len(all_words)
        for tag, _i1, _i2, j1, j2 in m.get_opcodes():
            if tag == "equal":
                for j in range(j1, j2):
                    correct[j] = True

        records.append({"source_text_id": sid,
                        "words": [{"word": w, **f, "correct": c}
                                  for (w, f), c in zip(all_words, correct)]})
        args.checkpoint.write_text(json.dumps(records, ensure_ascii=False))
        n += 1
        if i % 5 == 0 or i == len(base):
            log(f"  [{i}/{len(base)}] {sid} words={len(all_words)} ({(time.time()-t0)/max(n,1):.1f}s/session)")

    if args.num_shards > 1:
        log(f"Shard {args.shard} complete: {len(records)} sessions")
        return 0
    tag = "" if args.model == DEFAULT_MODEL else "_" + args.model.split("/")[-1]
    out = RESULTS_DIR / f"signals{tag}_{ts}.json"
    out.write_text(json.dumps({"n_sessions": len(records), "records": records}, indent=2, ensure_ascii=False))
    log(f"Written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
