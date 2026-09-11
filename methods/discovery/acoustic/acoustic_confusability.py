"""Acoustic confusability: a discovery signal read directly from Whisper's
own audio-to-text CROSS-ATTENTION, not from decoded text at all.

Why this is genuinely different from everything else in this thesis
----------------------------------------------------------------------
SUGD (Ch.5) reads decoding entropy and multi-sample disagreement --
both are properties of the model's TOKEN PROBABILITY distribution, i.e.
"how sure was the model about which word to write." TF-IDF and LLM-
proposal read the decoded TEXT after the fact. Round-trip (exp09) reads
translation consistency, also on decoded text.

None of them look at whether the AUDIO ITSELF was acoustically clear at
the moment a given word was produced. This module does: for each
generated token, Whisper's decoder attends over the encoder's audio-frame
representations (cross-attention) to decide what to write. If that
attention is sharply localized on a narrow span of frames, the model
found a clear, confident acoustic anchor for that token. If it is spread
diffusely across many frames, the model could not pin the token to a
specific moment in the audio -- consistent with genuine acoustic
difficulty (noise, overlapping speech, fast/slurred delivery, unclear
pronunciation) rather than a text-level property at all.

Extracted from a SINGLE greedy decode with attentions returned -- no
extra sampling passes (unlike SUGD's 5 temperature samples), no second
model, no downstream rescoring. Cost is one decode, same as the baseline
transcription already computed everywhere in this repo.

Metric: normalized entropy of the (layer- and head-averaged) cross-
attention distribution over encoder frames, per output token, in
[0, 1] (1 = attention spread perfectly uniformly over every frame,
0 = attention on a single frame). Grouped into words using the same
token-to-word grouping already used by SUGD
(`methods.discovery.sugd.sugd._group_tokens_into_words`), so the two
signals are directly comparable per word.

!! KNOWN BUG, DO NOT USE THIS MODULE AS-IS !!
------------------------------------------------
`decode_with_acoustic_confusability` below passes the whole audio array
straight to `model.generate()`. Whisper's processor SILENTLY TRUNCATES to
its native 30-second window in that case -- the failure mode documented in
bold in `main_prompt.md`, already found and fixed four separate times
elsewhere in this repo. This module reintroduced it as a fifth occurrence.

Measured consequence: 66.7 words/session analyzed instead of 370.8 under
correct chunking (~18% of the corpus). exp16's numbers were computed on
that truncated sample.

NOTE: the finding itself REPLICATES under correct chunking -- exp18
measured the same signal properly across all 126 sessions and got
AUC=0.577 vs exp16's 0.572. The bug is real, the conclusion holds. (An
earlier note here claimed the corrected AUC was 0.497 and that exp16 was
retracted; that was computed on partial data and was wrong. See
`results/tables/exp16_acoustic_confusability.md`.)

A correctly-chunked implementation of the same signal lives in
`experiments/exp18_word_error_detection/extract_signals.py`
(`process_chunk`, called per 30s window). Use that. This module is kept
only so the original (truncated) measurement stays reproducible.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from methods.discovery.sugd.sugd import _group_tokens_into_words  # noqa: E402

MODEL_NAME = "openai/whisper-large-v3"


def _load_model(device: str = "cuda"):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(MODEL_NAME)
    # `sdpa` (the default attention backend) cannot return attention
    # weights at all -- `output_attentions=True` silently produces None
    # instead of raising, which surfaces later as a confusing
    # "'NoneType' object is not subscriptable" deep inside generate()'s
    # postprocessing. `eager` is the only backend that actually computes
    # and returns cross-attentions.
    model = WhisperForConditionalGeneration.from_pretrained(
        MODEL_NAME, dtype=torch.float16, attn_implementation="eager",
    )
    model.to(device)
    model.eval()
    return processor, model


def _load_audio(audio_path: str, sample_rate: int = 16000):
    import librosa

    y, _sr = librosa.load(audio_path, sr=sample_rate, mono=True)
    return y


def _attention_entropy_per_token(cross_attentions, n_frames: int) -> list[float]:
    """cross_attentions: tuple (one per generated token) of tuples (one per
    decoder layer) of [batch, heads, 1, src_len] tensors, as returned by
    `generate(output_attentions=True, return_dict_in_generate=True)`.

    Returns one normalized-entropy float per generated token, averaged
    over layers and attention heads.
    """
    import torch

    out = []
    for step_attn in cross_attentions:
        # Average over the decoder layers Whisper actually uses for cross-attn
        # localization (all layers), then over heads -> [src_len]
        stacked = torch.stack([layer[0, :, 0, :] for layer in step_attn])  # [n_layers, heads, src_len]
        dist = stacked.mean(dim=(0, 1)).float()  # [src_len]
        dist = dist / dist.sum().clamp(min=1e-9)
        ent = -(dist * (dist + 1e-9).log()).sum()
        norm_ent = (ent / torch.log(torch.tensor(float(dist.shape[0])))).item()
        out.append(norm_ent)
    return out


def decode_with_acoustic_confusability(
    audio_path: str, device: str = "cuda", language: str = "es",
) -> list[tuple[str, float]]:
    """One greedy decode; returns (word, acoustic_confusability) pairs in order.

    Higher score = the model's attention was more spread out over the
    audio when producing that word = less acoustically anchored.
    """
    import torch

    processor, model = _load_model(device=device)
    audio = _load_audio(audio_path)
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt").to(device)
    inputs["input_features"] = inputs["input_features"].to(torch.float16)

    with torch.no_grad():
        out = model.generate(
            **inputs, language=language, task="transcribe",
            output_attentions=True, return_dict_in_generate=True,
            max_new_tokens=440,
        )

    token_ids = out.sequences[0].tolist()
    # cross_attentions[i] corresponds to generating token_ids[i+1] (the step
    # that produced it); the first id is the decoder start token, not generated.
    gen_ids = token_ids[1:]
    token_strs = [processor.tokenizer.convert_ids_to_tokens(i) for i in gen_ids]
    n_frames = out.cross_attentions[0][0].shape[-1]
    entropies = _attention_entropy_per_token(out.cross_attentions, n_frames)

    n = min(len(gen_ids), len(entropies))
    return _group_tokens_into_words(gen_ids[:n], token_strs[:n], entropies[:n], processor.tokenizer)


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    words = decode_with_acoustic_confusability(a.audio, device=a.device)
    print(json.dumps([{"word": w, "acoustic_confusability": round(e, 4)} for w, e in
                      sorted(words, key=lambda x: -x[1])], ensure_ascii=False, indent=2))
