"""Score the LoRA fine-tuned Whisper (no glossary injection) against this
thesis's training-free approach, on the SAME 106-pair held-out eval split
(see split.py) so the two are directly comparable.

Three arms are reported, all on the 106-pair split:
1. **Baseline**: unmodified Whisper large-v3, no adaptation of any kind
   (re-derived from exp01's saved results, filtered to this split).
2. **LoRA fine-tuned**: Whisper + the LoRA adapter trained in
   train_lora.py, no glossary injection -- isolates what training alone
   buys.
3. **Training-free (fused)**: this thesis's own approach, fused-glossary
   prompt injection (re-derived from exp02's saved results, filtered to
   this split) -- isolates what glossary injection alone buys, with zero
   training cost.

The point of this script is the three-way comparison, not any one arm in
isolation: it directly answers whether training-free glossary injection
gets close to, matches, or exceeds what a small amount of real in-domain
fine-tuning buys, on identical held-out data.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from methods.eval.bleu_chrf import corpus_bleu, corpus_chrf  # noqa: E402
from methods.eval.comet_kiwi import corpus_comet_kiwi  # noqa: E402
from methods.eval.significance import paired_bootstrap_mean  # noqa: E402

EVAL_SPLIT = REPO_ROOT / "data/eval_subset/finetune_eval_split.jsonl"
LORA_DIR = REPO_ROOT / "models/whisper-lora-epic"
BASELINE_FILE = REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
RESULTS_DIR = REPO_ROOT / "experiments/exp_finetune_baseline/results"

DEFAULT_MODEL_NAME = "openai/whisper-large-v3"


CHUNK_SEC = 30  # Whisper's fixed native input window


def transcribe_lora(audio_path: str, model, processor, device: str) -> str:
    """Transcribe with the LoRA-adapted model, chunked to Whisper's 30s window.

    A plain `model.generate()` call on `transformers.WhisperForConditionalGeneration`
    silently truncates any audio longer than 30 seconds — the feature
    extractor pads/truncates to a fixed 3000-frame mel spectrogram
    regardless of actual audio length, with no error or warning. Verified
    directly: several EPIC sessions with 500+ word references produced
    ~60-word hypotheses before this fix, tanking corpus BLEU/chrF via the
    brevity penalty despite the (truncated) transcript itself reading as
    fluent, on-topic text — nothing about the output looked obviously
    broken without checking hypothesis/reference length ratios directly.
    Fixed the same way as the SeamlessM4T long-audio fix
    (`methods/seamlessm4t/seamless_m4t.py`): chunk into 30s windows,
    transcribe each independently, concatenate.
    """
    import torch
    import librosa

    y, _ = librosa.load(audio_path, sr=16000, mono=True)
    chunk_len = CHUNK_SEC * 16000
    chunks = [y[i:i + chunk_len] for i in range(0, len(y), chunk_len)] or [y]

    texts = []
    for chunk in chunks:
        if len(chunk) == 0:
            continue
        inputs = processor(chunk, sampling_rate=16000, return_tensors="pt").to(device)
        inputs["input_features"] = inputs["input_features"].to(next(model.parameters()).dtype)
        with torch.no_grad():
            generated = model.generate(**inputs, language="es", task="transcribe", max_new_tokens=440)
        texts.append(processor.batch_decode(generated, skip_special_tokens=True)[0].strip())
    return " ".join(texts)


def score_lora(
    lora_dir: Path,
    eval_pairs_list: list[dict],
    baseline_all: list[dict],
    device: str | None = None,
    checkpoint_path: Path | None = None,
    log=print,
    model_name: str = DEFAULT_MODEL_NAME,
) -> dict:
    """Score one trained LoRA adapter against baseline on the given eval set.

    Extracted from the original single-split `main()` so
    `kfold_finetune.py` can call this once per fold's trained adapter,
    each time against the SAME fixed eval set, without duplicating the
    scoring loop. Adds per-session checkpointing (absent from the
    original single-run version) since a K-fold sweep runs this many
    times unattended over hours -- the same lesson learned the hard way
    with score_dynamic.py's OOM crashes this session.
    """
    import torch
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from methods.cascade.nllb_mt import translate

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    eval_pairs = {p["source_text_id"]: p for p in eval_pairs_list}
    eval_ids = set(eval_pairs.keys())
    log(f"Eval split: {len(eval_ids)} sessions")

    processor = WhisperProcessor.from_pretrained(model_name)
    # fp16 for eval (training itself stays fp32 in train_lora.py) -- fp32 eval
    # was OOMing alongside NLLB (also fp16) plus heavy external GPU contention
    # this session (2026-08-24); inference-only precision, doesn't affect the
    # trained adapter's weights, only this scoring pass's numerical precision.
    eval_dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    base_model = WhisperForConditionalGeneration.from_pretrained(model_name, dtype=eval_dtype)
    model = PeftModel.from_pretrained(base_model, str(lora_dir))
    model.to(device)
    model.eval()

    baseline_subset = [b for b in baseline_all if b["source_text_id"] in eval_ids]
    log(f"Baseline (filtered to eval split): {len(baseline_subset)} sessions")

    lora_per_utt: list[dict] = []
    done_sids: set[str] = set()
    if checkpoint_path is not None and checkpoint_path.exists():
        lora_per_utt = json.loads(checkpoint_path.read_text())
        done_sids = {u["source_text_id"] for u in lora_per_utt}
        log(f"Resuming from checkpoint {checkpoint_path}: {len(done_sids)}/{len(baseline_subset)} sessions already done")

    t0 = time.time()
    for i, b in enumerate(baseline_subset, 1):
        sid = b["source_text_id"]
        if sid in done_sids:
            continue
        audio_path = eval_pairs[sid]["source_media_file"]
        asr = transcribe_lora(audio_path, model, processor, device)
        mt = translate(asr, device=device)
        lora_per_utt.append({"source_text_id": sid, "asr_transcript": asr, "mt_output": mt})
        if checkpoint_path is not None:
            checkpoint_path.write_text(json.dumps(lora_per_utt, ensure_ascii=False))
        if i % 10 == 0 or i == len(baseline_subset):
            log(f"[{i}/{len(baseline_subset)}] {sid} ({time.time()-t0:.0f}s elapsed)")

    by_sid = {u["source_text_id"]: u for u in lora_per_utt}
    lora_per_utt = [by_sid[b["source_text_id"]] for b in baseline_subset]  # restore baseline order

    # Free the Whisper+LoRA and (module-cached) NLLB models before loading
    # COMET-Kiwi -- neither is needed past this point, and under heavy
    # external GPU contention this session, all three models resident at
    # once OOM'd even at fp16 (see main_prompt.md's 2026-08-24 K-fold note).
    if device.startswith("cuda"):
        import torch
        from methods.cascade.nllb_mt import _load_model as _nllb_load_model
        del model, base_model
        _nllb_load_model.cache_clear()
        torch.cuda.empty_cache()

    sources = [b["source_normalized"] for b in baseline_subset]
    refs = [b["reference_normalized"] for b in baseline_subset]
    lora_hyps = [u["mt_output"] for u in lora_per_utt]
    baseline_hyps = [b["mt_output"] for b in baseline_subset]

    lora_kiwi = corpus_comet_kiwi(sources, lora_hyps, normalize=False, gpus=1 if device.startswith("cuda") else 0, device=device)
    lora_bleu = corpus_bleu(refs, lora_hyps, normalize=False)
    lora_chrf = corpus_chrf(refs, lora_hyps, normalize=False)

    baseline_kiwi_scores = [b["comet_kiwi"] for b in baseline_subset]
    baseline_kiwi_mean = sum(baseline_kiwi_scores) / len(baseline_kiwi_scores)
    baseline_bleu = corpus_bleu(refs, baseline_hyps, normalize=False)
    baseline_chrf = corpus_chrf(refs, baseline_hyps, normalize=False)

    sig = paired_bootstrap_mean(lora_kiwi["segment_scores"], baseline_kiwi_scores)

    log(f"RESULT: Baseline COMET-Kiwi={baseline_kiwi_mean:.4f} BLEU={baseline_bleu:.2f} chrF={baseline_chrf:.2f} | "
        f"LoRA COMET-Kiwi={lora_kiwi['system_score']:.4f} BLEU={lora_bleu:.2f} chrF={lora_chrf:.2f} | "
        f"delta={sig['delta']:.4f} p={sig['p_value']:.4f}")

    return {
        "eval_n": len(baseline_subset),
        "baseline": {"comet_kiwi": baseline_kiwi_mean, "bleu": baseline_bleu, "chrf": baseline_chrf},
        "lora_finetuned": {"comet_kiwi": lora_kiwi["system_score"], "bleu": lora_bleu, "chrf": lora_chrf},
        "lora_vs_baseline_significance": sig,
        "per_utterance": lora_per_utt,
    }


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL_NAME)
    ap.add_argument("--lora-dir", type=Path, default=None)
    ap.add_argument("--baseline-file", type=Path, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    tag = args.model.split("/")[-1]
    lora_dir = args.lora_dir or (REPO_ROOT / f"models/whisper-lora-epic-{tag}"
                                 if tag != "whisper-large-v3" else REPO_ROOT / "models/whisper-lora-epic")
    baseline_file = args.baseline_file
    if baseline_file is None:
        if tag == "whisper-large-v3":
            baseline_file = BASELINE_FILE
        else:
            cands = sorted(RESULTS_DIR.glob(f"baseline_{tag}_*.jsonl"))
            if not cands:
                print(f"No fresh baseline found for {args.model} in {RESULTS_DIR} -- "
                      f"run gen_baseline.py --model {args.model} first.")
                return 1
            baseline_file = cands[-1]
    print(f"model={args.model}  lora_dir={lora_dir}  baseline_file={baseline_file.name}")

    eval_pairs_list = [json.loads(l) for l in EVAL_SPLIT.open()]
    baseline_all = [json.loads(l) for l in baseline_file.open()]
    out = score_lora(lora_dir, eval_pairs_list, baseline_all, device=args.device, model_name=args.model)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"lora_vs_baseline_{tag}_{time.strftime('%Y-%m-%d_%H-%M-%S')}.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nWritten: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
