"""Prompt-based glossary biasing (thesis Ch.6 S6.2.1).

Supplies glossary terms as text context ahead of decoding via Whisper's
`initial_prompt` mechanism, following the approach demonstrated by
Macháček et al. (2025) for a cascaded Whisper and EuroLLM pipeline
(thesis Ch.2 S2.1.1). No model weight is changed; the model conditions
its decoding on the supplied prompt text.

Length cap and term ordering
------------------------------
Whisper reserves half of its 448-token decoder context for the prompt,
capping `initial_prompt` at 224 tokens (`n_ctx // 2 - 1`) — anything
longer is silently truncated from the left (`docs/existing_methods_survey.md`
S1). A flat, unordered glossary dump does not get uniform attention: terms
nearer the end of the prompt (closer to the current decoding position)
receive disproportionately more attention (arXiv:2410.18363, cited in the
same survey section). `build_prompt` therefore truncates to the token
budget and places the highest-ranked (most important) terms *last*, so
truncation drops the lowest-ranked terms first and the terms that matter
most sit in the highest-attention position.
"""

from __future__ import annotations

MAX_PROMPT_TOKENS = 224


def build_prompt(
    ranked_terms: list[str],
    tokenizer,
    max_tokens: int = MAX_PROMPT_TOKENS,
) -> str:
    """Build an `initial_prompt` string from a ranked glossary.

    Args:
        ranked_terms: glossary terms, best/highest-impact first (i.e. the
            order produced by ranking, thesis Ch.6 S6.1 — NOT discovery
            order). Duplicates are removed, keeping the first (highest-
            ranked) occurrence.
        tokenizer: any tokenizer exposing `.encode()`/`.decode()` (the
            Whisper tokenizer, via `transformers.WhisperProcessor.tokenizer`
            or `faster_whisper`'s equivalent) — used to measure the actual
            token budget rather than approximating by word/character count.
        max_tokens: Whisper's `initial_prompt` cap (224 by default).

    Returns: a single string, terms joined by ", ", within budget, with
    the highest-ranked terms placed last.
    """
    seen: set[str] = set()
    deduped: list[str] = []
    for t in ranked_terms:
        norm = t.strip()
        key = norm.lower()
        if norm and key not in seen:
            seen.add(key)
            deduped.append(norm)

    # Build from the lowest-ranked end inward, keeping terms that still fit,
    # so the terms that get dropped under the token cap are the
    # lowest-ranked ones, and the surviving highest-ranked terms end up
    # last in the final string (closest to the decoding position).
    kept: list[str] = []
    for term in reversed(deduped):
        candidate = ", ".join([term] + kept)
        if len(tokenizer.encode(candidate)) <= max_tokens:
            kept = [term] + kept
        else:
            break

    return ", ".join(kept)
