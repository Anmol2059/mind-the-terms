"""Whisper large-v3 ASR stage of the cascade (thesis Ch.4 S4.1.1).

No fine-tuning, no biasing at this stage — this module is the exp01
baseline arm. Biasing (prompt-based / logit-level, `methods/injection/`)
hooks into the same decode call via `initial_prompt` / logits processors,
added later without changing this module's default-decode path.

Uses faster-whisper (CTranslate2 backend) rather than openai-whisper or
plain `transformers`, since CTranslate2 is also the backend the thesis
uses for logit-level biasing (`sequence_bias`, Ch.6 S6.2.2) — keeping the
same backend across baseline and biased arms avoids a confound where a
result difference is actually a backend difference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

MODEL_NAME = "large-v3"


@dataclass
class WhisperDecodeConfig:
    """Mirrors configs/global_config.yaml `decoding` block."""

    language: str = "es"
    task: str = "transcribe"
    temperature: float = 0.0
    beam_size: int = 5
    initial_prompt: str | None = None          # prompt-based biasing hook
    condition_on_previous_text: bool = False    # EPIC pairs are short, standalone speeches


@lru_cache(maxsize=1)
def _load_model(device: str = "cuda", compute_type: str = "float16"):
    from faster_whisper import WhisperModel

    # CTranslate2 (faster-whisper's backend) wants device="cuda" plus a
    # separate device_index, not PyTorch/transformers-style "cuda:N" —
    # confirmed directly: WhisperModel("cuda:0", ...) raises
    # ValueError("unsupported device cuda:0").
    if ":" in device:
        base_device, index_str = device.split(":", 1)
        return WhisperModel(MODEL_NAME, device=base_device, device_index=int(index_str), compute_type=compute_type)
    return WhisperModel(MODEL_NAME, device=device, compute_type=compute_type)


def transcribe(
    audio_path: str,
    config: WhisperDecodeConfig | None = None,
    device: str = "cuda",
    compute_type: str = "float16",
) -> str:
    """Transcribe one audio file, return the concatenated segment text.

    faster-whisper yields segments lazily; concatenating them here gives a
    single flat transcript comparable to the EPIC reference transcripts
    (which are also flat text, not segment-timed).
    """
    model = _load_model(device=device, compute_type=compute_type)
    cfg = config or WhisperDecodeConfig()

    segments, _info = model.transcribe(
        audio_path,
        language=cfg.language,
        task=cfg.task,
        temperature=cfg.temperature,
        beam_size=cfg.beam_size,
        initial_prompt=cfg.initial_prompt,
        condition_on_previous_text=cfg.condition_on_previous_text,
    )
    return " ".join(seg.text.strip() for seg in segments).strip()
