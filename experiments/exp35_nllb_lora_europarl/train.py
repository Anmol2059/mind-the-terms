"""exp35 step 2 -- LoRA fine-tune NLLB-200-3.3B on the decontaminated
Europarl sample (prepare_data.py): a trained, in-domain MT baseline for the
training-free translation-side glossary bias.

LoRA r=16 on all attention projections, bf16, 1 epoch, AdamW lr 1e-4,
linear warmup/decay, effective batch 32. Validation loss is logged before
and after so a reader can see the adapter actually learned the domain.

    CUDA_VISIBLE_DEVICES=1 python experiments/exp35_nllb_lora_europarl/train.py
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data/processed/exp35_europarl"
OUTDIR = REPO / "models/nllb-lora-europarl"
MODEL = "facebook/nllb-200-3.3B"
BS, ACC, LR, MAXLEN, EPOCHS, WARMUP = 16, 2, 1e-4, 128, 1, 100


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke test only")
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(MODEL, src_lang="spa_Latn", tgt_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(args.device)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="SEQ_2_SEQ_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"]))
    model.print_trainable_parameters()

    train = [json.loads(l) for l in (DATA / "train.jsonl").open()]
    val = [json.loads(l) for l in (DATA / "val.jsonl").open()]

    def batches(data, bs, shuffle, seed):
        idx = list(range(len(data)))
        if shuffle:
            random.Random(seed).shuffle(idx)
        for i in range(0, len(idx), bs):
            b = [data[j] for j in idx[i:i + bs]]
            enc = tok([x["es"] for x in b], text_target=[x["en"] for x in b],
                      max_length=MAXLEN, truncation=True, padding=True, return_tensors="pt")
            enc["labels"][enc["labels"] == tok.pad_token_id] = -100
            yield {k: v.to(args.device) for k, v in enc.items()}

    def val_loss():
        model.eval()
        tot = n = 0
        with torch.no_grad():
            for b in batches(val, 32, False, 0):
                ntok = int((b["labels"] != -100).sum())
                tot += float(model(**b).loss) * ntok
                n += ntok
        model.train()
        return tot / n

    total_steps = math.ceil(len(train) / (BS * ACC)) * EPOCHS
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    sched = get_linear_schedule_with_warmup(opt, WARMUP, total_steps)

    before = val_loss()
    print(f"val loss before: {before:.4f}; {len(train)} pairs, {total_steps} optimizer steps", flush=True)
    model.train()
    step, t0, run_loss = 0, time.time(), 0.0
    for ep in range(EPOCHS):
        for i, b in enumerate(batches(train, BS, True, 42 + ep)):
            loss = model(**b).loss / ACC
            loss.backward()
            run_loss += float(loss)
            if (i + 1) % ACC:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                el = time.time() - t0
                print(f"  step {step}/{total_steps}  loss {run_loss / 50:.4f}  "
                      f"{el / 60:.1f} min elapsed, ~{el / step * (total_steps - step) / 60:.0f} min left", flush=True)
                run_loss = 0.0
            if step >= total_steps:
                break
        if step >= total_steps:
            break

    after = val_loss()
    print(f"val loss after: {after:.4f} (before {before:.4f})", flush=True)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTDIR)
    (OUTDIR / "train_stats.json").write_text(json.dumps({
        "base_model": MODEL, "train_pairs": len(train), "steps": step,
        "batch": BS, "grad_accum": ACC, "lr": LR, "max_len": MAXLEN, "epochs": EPOCHS,
        "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "targets": "q,k,v,out_proj"},
        "val_loss_before": before, "val_loss_after": after,
        "minutes": (time.time() - t0) / 60}, indent=1))
    print(f"saved adapter to {OUTDIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
