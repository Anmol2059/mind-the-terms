"""Generate a fresh, unadapted ASR->MT baseline for the LoRA comparison, on
whatever model `run.py`'s `score_lora` will compare a LoRA adapter against.

Why this exists rather than reusing exp01's baseline
------------------------------------------------------
exp01's baseline (`experiments/exp01_baseline/run.py`) uses faster-whisper
(CTranslate2), a different backend from the HF `transformers` path this
LoRA comparison uses everywhere else -- PEFT adapters only attach to HF
`transformers` models, so the LoRA arm has no choice. Comparing a
faster-whisper baseline against an HF-transformers LoRA arm would let a
backend difference masquerade as a fine-tuning effect, exactly the confound
`methods/cascade/whisper_asr.py`'s own docstring warns about for a
different pair of arms. This script keeps both sides of the comparison on
the identical HF `transformers` code path (`run.py`'s own
`transcribe_lora`, called here without a PEFT wrapper) so the only
difference between baseline and LoRA is the adapter weights.

Output format matches exp01's per-utterance JSONL exactly (source_text_id,
mt_output, comet_kiwi, source_normalized, reference_normalized, ...) so it
drops straight into `run.py`'s `score_lora(baseline_all=...)` unchanged.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from methods.eval.bleu_chrf import corpus_bleu, corpus_chrf  # noqa: E402
from methods.eval.comet_kiwi import corpus_comet_kiwi  # noqa: E402
from methods.eval.normalization import normalize_epic_transcript  # noqa: E402

RESULTS_DIR = REPO_ROOT / "experiments/exp_finetune_baseline/results"
ALL_PAIRS = REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl"


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--checkpoint", type=Path, default=None)
    args = ap.parse_args()

    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from methods.cascade.nllb_mt import translate
    from run import transcribe_lora  # exact same chunked HF transcription path

    tag = args.model.split("/")[-1]
    ckpt = args.checkpoint or RESULTS_DIR / f".checkpoint_baseline_{tag}.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    pairs = [json.loads(l) for l in ALL_PAIRS.open()]
    print(f"{len(pairs)} sessions, model={args.model}")

    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(args.model, dtype=dtype)
    model.to(args.device)
    model.eval()

    rows: list[dict] = json.loads(ckpt.read_text()) if ckpt.exists() else []
    done = {r["source_text_id"] for r in rows}
    print(f"{len(done)} already done")

    t0 = time.time()
    for i, p in enumerate(pairs, 1):
        sid = p["source_text_id"]
        if sid in done:
            continue
        asr = transcribe_lora(p["source_media_file"], model, processor, args.device)
        mt = translate(asr, device=args.device)
        source_norm = normalize_epic_transcript(open(p["source_transcript_file"], encoding="utf-8").read())
        ref_norm = normalize_epic_transcript(open(p["target_transcript_file"], encoding="utf-8").read())
        rows.append({"source_text_id": sid, "target_text_id": p.get("target_text_id", ""),
                    "asr_transcript": asr, "mt_output": mt,
                    "source_normalized": source_norm, "reference_normalized": ref_norm})
        ckpt.write_text(json.dumps(rows, ensure_ascii=False))
        if i % 10 == 0 or i == len(pairs):
            print(f"[{i}/{len(pairs)}] {sid} ({time.time()-t0:.0f}s elapsed)", flush=True)

    sources = [r["source_normalized"] for r in rows]
    hyps = [r["mt_output"] for r in rows]
    refs = [r["reference_normalized"] for r in rows]
    kiwi = corpus_comet_kiwi(sources, hyps, normalize=False,
                             gpus=1 if args.device.startswith("cuda") else 0, device=args.device)
    for r, s in zip(rows, kiwi["segment_scores"]):
        r["comet_kiwi"] = s
    bleu = corpus_bleu(refs, hyps, normalize=False)
    chrf = corpus_chrf(refs, hyps, normalize=False)
    print(f"RESULT: COMET-Kiwi={kiwi['system_score']:.4f} BLEU={bleu:.2f} chrF={chrf:.2f}")

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = RESULTS_DIR / f"baseline_{tag}_{ts}.jsonl"
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
