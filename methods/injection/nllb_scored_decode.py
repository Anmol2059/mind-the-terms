"""Sentence-level NLLB decode that also returns per-word chosen-token
probability, with an optional single term biased -- the MT-side analogue
of methods.injection.scored_decode (Whisper's exp27 Component C).

Exists for exp30's counterfactual gate: does biasing NLLB toward a specific
candidate term actually raise the model's own probability of producing that
term, on the sentence where it should appear? Same C = max(0, P_biased -
P_unbiased) construction exp27 uses on the ASR side, applied here to the
side exp29 showed carries the real end-to-end effect.

Deliberately sentence-level, not whole-session: exp27's audio-side probe is
localized to the 30s chunk containing the candidate, for the same reason --
decoding the full multi-sentence session once per candidate would multiply
this experiment's cost by the number of candidates per session (~6x).
"""

from __future__ import annotations

from functools import lru_cache

import torch

MODEL_NAME = "facebook/nllb-200-3.3B"
SRC_LANG = "spa_Latn"
TGT_LANG = "eng_Latn"


@lru_cache(maxsize=1)
def _load_model(device: str = "cuda"):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, src_lang=SRC_LANG)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, dtype=torch.float16)
    model.to(device)
    model.eval()
    return tokenizer, model


def _group_words_with_prob(token_ids, token_strs, p_chosen, tokenizer):
    """NLLB's tokenizer marks a new word with a leading '▁' (sentencepiece),
    not Whisper's 'Ġ' -- otherwise identical grouping convention to
    scored_decode._group_words_with_prob."""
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
        if tok in ("</s>", "<pad>") or tok.startswith("<"):
            continue
        if tok.startswith("▁") and cur_ids:
            flush()
            cur_ids, cur_p = [], []
        cur_ids.append(tid)
        cur_p.append(p)
    flush()
    return words


def translate_sentence_scored(
    sentence: str,
    bias_term: str | None = None,
    weight: float = 4.0,
    device: str = "cuda",
    max_new_tokens: int = 200,
) -> list[tuple[str, float]]:
    """Translate one Spanish sentence, optionally with ONE English term
    logit-biased, returning [(english_word, chosen_token_probability), ...].

    `bias_term=None` gives the unbiased probe; a real term gives the biased
    one. Deliberately GREEDY (num_beams=1), matching exp27's Whisper-side
    scored decode exactly, not the real pipeline's beam_size=5: with beam
    search, `out.scores` returns pre-selection logits for every beam at
    each step, and beams get reordered internally, so `scores[i][0]` does
    NOT reliably correspond to the beam that produced the final sequence.
    Confirmed by direct smoke test -- beam_size=5 here silently reported
    near-zero probability for words the model produced fluently. Greedy
    decoding has exactly one path, so this ambiguity cannot arise. The
    real end-to-end translation (nllb_mt.translate /
    nllb_logit_biasing.translate_with_bias) is unaffected and keeps
    beam_size=5; only this probe uses greedy.
    """
    from transformers import LogitsProcessorList, SequenceBiasLogitsProcessor

    tokenizer, model = _load_model(device)
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=1024).to(device)

    kwargs: dict = {
        "forced_bos_token_id": tokenizer.convert_tokens_to_ids(TGT_LANG),
        "do_sample": False, "num_beams": 1, "max_new_tokens": max_new_tokens,
        "output_scores": True, "return_dict_in_generate": True,
    }
    if bias_term:
        bases = {bias_term, f" {bias_term}", bias_term.capitalize(), f" {bias_term.capitalize()}"}
        # trailing punctuation changes the token sequence (e.g. sentence-final
        # "Gebhardt." tokenizes differently from "Gebhardt") -- without these
        # variants the bias can miss the exact tokens the model actually needs,
        # discovered by direct smoke test: biasing "Gebhardt" alone LOWERED the
        # probability of the sentence-final "Gebhardt." that was actually chosen.
        variants = set()
        for b in bases:
            variants.add(b)
            for suffix in (".", ",", ";", ":"):
                variants.add(b + suffix)
        sequence_bias = {}
        for v in variants:
            ids = tuple(tokenizer.encode(v, add_special_tokens=False))
            if ids:
                sequence_bias[ids] = weight
        if sequence_bias:
            bias_list = [[list(ids), val] for ids, val in sequence_bias.items()]
            kwargs["logits_processor"] = LogitsProcessorList(
                [SequenceBiasLogitsProcessor(sequence_bias=bias_list)]
            )

    with torch.no_grad():
        out = model.generate(**inputs, **kwargs)

    # beam search returns per-step scores already reduced to the chosen beam
    # (num_return_sequences=1 default), so out.scores[i] is one row of
    # per-token beam-adjusted log-probs for the single output sequence.
    seq = out.sequences[0]
    n_steps = len(out.scores)
    gen_ids = seq[-n_steps:].tolist() if n_steps <= len(seq) else seq.tolist()

    p_chosen = []
    for i, step_logits in enumerate(out.scores):
        row = step_logits[0] if step_logits.dim() > 1 else step_logits
        probs = torch.softmax(row.float(), dim=-1)
        chosen = gen_ids[i] if i < len(gen_ids) else int(probs.argmax())
        chosen = max(0, min(chosen, probs.shape[-1] - 1))
        p_chosen.append(probs[chosen].clamp_min(1e-12).item())

    n = min(len(gen_ids), len(p_chosen))
    toks = tokenizer.convert_ids_to_tokens(gen_ids[:n])
    return _group_words_with_prob(gen_ids[:n], toks, p_chosen[:n], tokenizer)
