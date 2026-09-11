"""SeamlessM4T v2: end-to-end speech-to-text translation (thesis Ch.4 S4.2).

The comparison system against the cascade (`methods/cascade/`). Same
audio, same protocol, no glossary adaptation applied here — this is the
exp01 baseline arm for SeamlessM4T v2. Unlike the cascade, there is no
separate ASR-then-MT step: the model goes directly from Spanish audio to
English text (S2TT task), which is the whole point of including it as a
comparison point (Ch.4 S4.2 — cascade vs. direct architecture, per the
Ch.2 literature contrast).

Uses the `facebook/seamless-m4t-v2-large` checkpoint via `transformers`
(no fine-tuning, used as released). Audio is loaded and resampled to
16 kHz mono to match `configs/global_config.yaml`'s audio block, same as
the cascade's Whisper stage.

Chunking, and why it's here
----------------------------
Verified against real EPIC audio: the speech encoder's relative position
embedding scales badly with input length (looks quadratic in practice) —
253s of audio processed fine, 375s triggered a CUDA OOM trying to
allocate 42 GiB for a single utterance on a 48 GB GPU. EPIC speeches run
up to ~700s+, so long-form input has to be chunked before it reaches the
model; `translate_speech` splits audio into fixed-length windows and
concatenates each window's output. This is a real limitation of the
released checkpoint on long-form audio, not specific to this repo — the
same ceiling would hit any single-utterance-at-a-time use of this model
on parliamentary-speech-length input.
"""

from __future__ import annotations

from functools import lru_cache

MODEL_NAME = "facebook/seamless-m4t-v2-large"
SRC_LANG = "spa"
TGT_LANG = "eng"
SAMPLE_RATE = 16000
MAX_CHUNK_SEC = 30  # well under the ~300-375s OOM threshold observed


@lru_cache(maxsize=1)
def _load_model(device: str = "cuda"):
    import torch
    from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText

    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model = SeamlessM4Tv2ForSpeechToText.from_pretrained(MODEL_NAME, dtype=torch.float16)
    model.to(device)
    model.eval()
    return processor, model


def _load_audio(audio_path: str):
    import librosa

    y, _sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    return y


def _translate_chunk(audio_chunk, processor, model, device: str, beam_size: int) -> str:
    import torch

    inputs = processor(audio=audio_chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt").to(device)
    inputs = {k: (v.to(torch.float16) if v.is_floating_point() else v) for k, v in inputs.items()}

    with torch.no_grad():
        generated = model.generate(
            **inputs,
            tgt_lang=TGT_LANG,
            num_beams=beam_size,
        )
    return processor.decode(generated[0].tolist(), skip_special_tokens=True).strip()


def translate_speech(
    audio_path: str,
    device: str = "cuda",
    beam_size: int = 5,
    max_chunk_sec: int = MAX_CHUNK_SEC,
) -> str:
    """Spanish audio in, English text out. Direct S2TT, no intermediate ASR text.

    Splits audio longer than `max_chunk_sec` into fixed-length windows (see
    module docstring — the model OOMs on long single-utterance input) and
    concatenates each window's translation.
    """
    processor, model = _load_model(device=device)
    audio = _load_audio(audio_path)

    chunk_len = max_chunk_sec * SAMPLE_RATE
    chunks = [audio[i:i + chunk_len] for i in range(0, len(audio), chunk_len)] or [audio]
    translated = [_translate_chunk(c, processor, model, device, beam_size) for c in chunks if len(c) > 0]
    return " ".join(translated)
