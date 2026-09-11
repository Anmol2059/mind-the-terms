"""Prompt-biased decode that also returns per-word chosen-token probability.

Exists for exp27's counterfactual-utility term (Component A's `C` factor,
`experiments/exp27_utility_gated_selection/build_utility_glossary.py`), which
needs to know how confidently the model produces a specific word once that
word has been supplied as a prompt hint, not just the decoded text.

Deliberately built as a thin variant of two already-tested code paths rather
than a new one: the prompt-injection mechanics are copied unchanged from
`methods.injection.small_model_apply.transcribe_with_plan`, and the per-word
scoring is copied unchanged from
`experiments.exp18_word_error_detection.extract_signals.process_chunk` /
`_group_words_multifeature`. This repo has hit real bugs from hand-rolled
audio chunking and decoding five separate times (see main_prompt.md); reusing
tested mechanics for both halves of this function is a deliberate response to
that, not an oversight.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

CHUNK_SEC = 30


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s.casefold())
    return "".join(c for c in s if unicodedata.category(c) != "Mn").strip(".,;:!?¿¡\"'()")


@lru_cache(maxsize=1)
def _load_model(model_name: str, device: str):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name, dtype=torch.float16)
    model.to(device)
    model.eval()
    return processor, model


def _load_audio(path: str, sr: int = 16000):
    import librosa
    y, _sr = librosa.load(path, sr=sr, mono=True)
    return y


def _group_words_with_prob(token_ids, token_strs, p_chosen, tokenizer):
    """Same BPE word-grouping convention as exp18's `_group_words_multifeature`,
    but aggregates a chosen-token probability per word (geometric mean across
    the word's tokens) instead of the four detection signals."""
    words, cur_ids, cur_p = [], [], []

    def flush():
        if not cur_ids:
            return
        text = tokenizer.decode(cur_ids, skip_special_tokens=True).strip()
        if text:
            import math
            gm = math.exp(sum(math.log(max(p, 1e-12)) for p in cur_p) / len(cur_p))
            words.append((text, gm))

    for tid, tok, p in zip(token_ids, token_strs, p_chosen):
        if tok.startswith("<|"):
            continue
        if (tok.startswith("Ġ") or tok.startswith(" ")) and cur_ids:
            flush()
            cur_ids, cur_p = [], []
        cur_ids.append(tid)
        cur_p.append(p)
    flush()
    return words


def transcribe_chunk_with_prompt_scored(
    chunk,
    prompt_terms: list[str],
    model_name: str,
    device: str = "cuda",
    max_prompt_tokens: int = 128,
) -> list[tuple[str, float]]:
    """Decode one <=30s audio chunk with `prompt_terms` supplied as a prompt
    hint (identical mechanism to `small_model_apply.transcribe_with_plan`),
    returning [(word, chosen_token_probability), ...] under THAT biased
    decode -- i.e. how confident the model is in each word it actually
    produced once the prompt hint was in effect, not the unbiased baseline.
    """
    import torch

    from methods.injection.prompt_biasing import build_prompt

    processor, model = _load_model(model_name, device)
    tokenizer = processor.tokenizer

    prompt_ids = None
    if prompt_terms:
        prompt_text = build_prompt(prompt_terms, tokenizer, max_tokens=max_prompt_tokens)
        if prompt_text:
            prompt_ids = processor.get_prompt_ids(prompt_text, return_tensors="pt").to(device)

    inputs = processor(chunk, sampling_rate=16000, return_tensors="pt").to(device)
    inputs["input_features"] = inputs["input_features"].to(torch.float16)

    n_prompt = int(prompt_ids.shape[-1]) if prompt_ids is not None else 0
    max_new = max(64, min(440, 448 - n_prompt - 8))
    kwargs: dict = {"language": "es", "task": "transcribe", "do_sample": False, "num_beams": 1,
                    "output_scores": True, "return_dict_in_generate": True, "max_new_tokens": max_new}
    if prompt_ids is not None:
        kwargs["prompt_ids"] = prompt_ids

    with torch.no_grad():
        out = model.generate(**inputs, **kwargs)

    seq = out.sequences[0]
    n_steps = len(out.scores)
    gen_ids = seq[-n_steps:].tolist() if n_steps <= len(seq) else seq.tolist()

    p_chosen = []
    for i, step_logits in enumerate(out.scores):
        probs = torch.softmax(step_logits[0].float(), dim=-1)
        chosen = gen_ids[i] if i < len(gen_ids) else int(probs.argmax())
        p_chosen.append(probs[chosen].clamp_min(1e-12).item())

    n = min(len(gen_ids), len(p_chosen))
    toks = tokenizer.convert_ids_to_tokens(gen_ids[:n])
    return _group_words_with_prob(gen_ids[:n], toks, p_chosen[:n], tokenizer)
