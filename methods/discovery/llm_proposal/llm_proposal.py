"""LLM-based term proposal (thesis Ch.5 S5.4).

The third discovery method: supplies an LLM with available context (the
ASR transcript produced so far, and/or session metadata such as topic)
and asks it to propose likely domain-specific or difficult terms. This is
the only one of the three discovery methods that can propose a term the
model expects given the topic *before* that term has actually been
spoken or written anywhere in the session — the case neither SUGD nor
TF-IDF extraction can handle, since both require the term to already
appear, in audio or in text, before they can flag it.

Uses a small local instruction-tuned model (Qwen2.5-1.5B-Instruct) rather
than a hosted API, consistent with the training-free, self-contained,
local-inference philosophy this thesis applies elsewhere (see
InterpretBench's own local-LLM choice, thesis Ch.8 S8.2). 1.5B is
deliberately small: this is a term-proposal task from a short prompt, not
open-ended generation, and keeping the model small matters for a
discovery stage meant to run per-session without becoming the pipeline's
bottleneck.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

_PROMPT_TEMPLATE = """You are assisting a Spanish-to-English interpreter for a European \
Parliament session. Given the session topic and the transcript so far, list the \
domain-specific, technical, or institutional terms (Spanish) that are likely to be \
important or difficult to render correctly. Focus on terms specific to this topic, not \
common words. Return ONLY a JSON array of strings, lowercase, no explanation.

Topic: {topic}
Transcript so far: {transcript}

JSON array:"""


@lru_cache(maxsize=1)
def _load_model(device: str = "cuda"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16)
    model.to(device)
    model.eval()
    return tokenizer, model


def _extract_json_array(text: str) -> list[str]:
    match = re.search(r"\[.*?\]", text, re.DOTALL)
    if not match:
        return []
    try:
        parsed = json.loads(match.group())
        return [str(t).strip().lower() for t in parsed if isinstance(t, (str, int, float)) and str(t).strip()]
    except (json.JSONDecodeError, TypeError):
        return []


def propose_terms(
    transcript_so_far: str,
    topic: str = "",
    device: str = "cuda",
    max_new_tokens: int = 200,
) -> list[str]:
    """Propose candidate domain terms from session context, no audio needed.

    Returns a list of lowercase term strings (may be empty if the model's
    output didn't parse as valid JSON — the caller's fusion step should
    treat an empty list as "no proposal this call", not an error).
    """
    import torch

    tokenizer, model = _load_model(device=device)
    prompt = _PROMPT_TEMPLATE.format(topic=topic or "unspecified", transcript=transcript_so_far[:2000])

    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(device)

    with torch.no_grad():
        out = model.generate(
            inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True)
    return _extract_json_array(generated)
