"""Full cascade: audio -> Whisper large-v3 (ES) -> NLLB-200-3.3B (EN).

This is the exp01 baseline arm (thesis Ch.4, Ch.7 S7.1) when called with
no glossary config. Glossary injection (exp02-exp04) hooks into
`whisper_asr.transcribe` via `WhisperDecodeConfig.initial_prompt` and,
separately, via a logits processor not yet wired in here
(`methods/injection/logit_biasing.py`, TBD).
"""

from __future__ import annotations

from dataclasses import dataclass

from methods.cascade.nllb_mt import translate
from methods.cascade.whisper_asr import WhisperDecodeConfig, transcribe


@dataclass
class CascadeResult:
    audio_path: str
    asr_transcript: str
    mt_output: str


def run_cascade(
    audio_path: str,
    whisper_config: WhisperDecodeConfig | None = None,
    device: str = "cuda",
) -> CascadeResult:
    asr_transcript = transcribe(audio_path, config=whisper_config, device=device)
    mt_output = translate(asr_transcript, device=device)
    return CascadeResult(audio_path=audio_path, asr_transcript=asr_transcript, mt_output=mt_output)
