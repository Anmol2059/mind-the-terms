"""LoRA fine-tune Whisper large-v3 on the 20-session, 7-minute training
split (see split.py) -- the trained-adaptation comparison point against
this thesis's training-free glossary injection.

This is deliberately closer to DAS's own recipe (Ch.2 S2.2: LoRA adapters
on Whisper's decoder) than a from-scratch design, but trains on real
in-domain audio-transcript pairs directly rather than DAS's LLM-generated,
TTS-synthesized data -- arguably a more favorable setup for the trained
baseline, since it never has to bridge a synthetic-to-real domain gap.

7 minutes of training audio is small by fine-tuning standards; this is a
direct consequence of EPIC v2.0's ES->EN evaluation subset being only
6.11 hours total with a 30-second training-window ceiling (Whisper's
fixed input length -- see split.py). Scaling this up would mean either
chunking longer EPIC sessions (adds alignment complexity, not done here)
or sourcing training audio outside EPIC entirely (changes the domain-match
comparison). Reported honestly at this scale rather than avoided.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from methods.eval.normalization import normalize_epic_transcript  # noqa: E402

DEFAULT_MODEL_NAME = "openai/whisper-large-v3"
TRAIN_SPLIT = REPO_ROOT / "data/eval_subset/finetune_train_split.jsonl"


def output_dir_for(model_name: str) -> Path:
    tag = model_name.split("/")[-1]
    return REPO_ROOT / f"models/whisper-lora-epic-{tag}" if tag != "whisper-large-v3" else REPO_ROOT / "models/whisper-lora-epic"


def load_audio(path: str, sr: int = 16000):
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def train_lora(pairs: list[dict], output_dir: Path, device: str | None = None,
              model_name: str = DEFAULT_MODEL_NAME) -> None:
    """Train a fresh LoRA adapter on exactly the given session pairs, save to output_dir.

    Extracted from the original single-split `main()` so
    `kfold_finetune.py` can call this once per fold with a different
    training subset each time, without duplicating the training loop.
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name, dtype=torch.float32)
    model.generation_config.language = "es"
    model.generation_config.task = "transcribe"

    lora_config = LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05, bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False

    print(f"Loading {len(pairs)} training examples...")

    examples = []
    for p in pairs:
        audio = load_audio(p["source_media_file"])
        transcript = normalize_epic_transcript(open(p["source_transcript_file"], encoding="utf-8").read())
        input_features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features[0]
        labels = processor.tokenizer(transcript, return_tensors="pt").input_ids[0]
        examples.append({"input_features": input_features, "labels": labels})

    class SimpleDataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(examples)

        def __getitem__(self, i):
            return examples[i]

    def collate(batch):
        input_features = torch.stack([b["input_features"] for b in batch])
        labels = [b["labels"] for b in batch]
        max_len = max(len(l) for l in labels)
        pad_id = processor.tokenizer.pad_token_id
        padded = torch.full((len(labels), max_len), pad_id, dtype=torch.long)
        for i, l in enumerate(labels):
            padded[i, : len(l)] = l
        padded[padded == pad_id] = -100
        return {"input_features": input_features, "labels": padded}

    args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        num_train_epochs=5,
        learning_rate=1e-4,
        fp16=False,  # LoRA training in fp32 for stability at this tiny scale
        logging_steps=5,
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        label_names=["labels"],
    )

    trainer = Seq2SeqTrainer(
        model=model, args=args, train_dataset=SimpleDataset(), data_collator=collate,
    )
    trainer.train()

    model.save_pretrained(str(output_dir))
    print(f"LoRA adapter saved to {output_dir}")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL_NAME)
    args = ap.parse_args()
    pairs = [json.loads(l) for l in TRAIN_SPLIT.open()]
    train_lora(pairs, output_dir_for(args.model), model_name=args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
