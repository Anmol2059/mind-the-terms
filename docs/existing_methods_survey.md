# Existing Methods Survey

Prior-art survey for the three methods compared in this repo. Purpose: to
show, before writing any experiment code, that (a) the two baselines are
sensible things to compare against, (b) real off-the-shelf implementations
exist so we are not reinventing them, and (c) SUGD is genuinely distinct from
existing entropy-based Whisper work.

## 1. Prompt-based biasing

### How Whisper's `initial_prompt` works

Whisper's decoder is prefixed with special tokens plus (optionally) a
user-supplied "previous text" prompt token stream that the model attends to
while generating the current segment. In `openai-whisper`, this is exposed as
`decode_options["initial_prompt"]`; in `transformers`, as the
`prompt_ids` argument to `WhisperForConditionalGeneration.generate`.

### Length limit

Whisper reserves half of its 448-token decoder context for the prompt,
capping `initial_prompt` at **224 tokens** (`n_ctx // 2 - 1` in the
reference implementation). Anything longer is silently truncated from the
left.

### Attention imbalance across long prompts

Documented in "Contextual Biasing to Improve Domain-specific Custom
Vocabulary Audio Transcription without Explicit Fine-Tuning of Whisper
Model" (arXiv:2410.18363): a long flat glossary passed as `initial_prompt`
does not get uniform attention. Tokens near the end of the prompt (closer
to the current decoding position) receive disproportionately more
attention, so terms early in the list are effectively down-weighted. The
paper's mitigation is to rank / re-order the glossary so that the terms
most likely to occur in the current utterance sit near the end of the
prompt.

**Implication for this repo:** the "flat prompt" variant is a fair baseline
but is expected to underperform a ranked / truncated variant. Both variants
are explicitly compared in the glossary-injection architecture
experimentation described in `docs/architecture.md`.

## 2. Contextual / logit-level biasing

### HuggingFace `SequenceBiasLogitsProcessor`

Built into `transformers.generation.logits_process`. Takes a mapping from
token-id sequences to additive bias values, and at each decoding step adds
those biases to the logits of the corresponding continuation tokens. Works
for any HF causal / seq2seq model, including Whisper. No training needed;
directly usable. The one gotcha is that biases must be keyed on
tokenizer-specific token-id tuples, not surface strings, so the glossary
must be tokenised with the exact Whisper tokenizer being used.

### CTranslate2 `sequence_bias` / `prefix_bias_beta`

CTranslate2 exposes a shallow contextual-biasing mechanism for Whisper via
`sequence_bias` (a list of `(token_ids, bias)` pairs) and
`prefix_bias_beta` (a scaling parameter on how strongly a target prefix is
enforced). Implemented directly in the C++ decoder loop, so it is faster
than a Python-side logits processor and integrates cleanly with
`faster-whisper`. Directly usable, no training.

### WhisperBiasing (TCPGen)

Research implementation at github.com/BriansIDP/WhisperBiasing. Uses a
Tree-Constrained Pointer Generator (TCPGen) module attached to Whisper's
decoder, trained to bias generation toward a set of "biasing words" while
Whisper's own parameters remain frozen. Heavier weight than the previous
two: requires training the TCPGen head on paired audio + biasing lists.
Worth reading as the closest prior work to a *learned* biasing approach,
but not directly reused here — this repo is training-free by design.

### NeMo TurboBias

NVIDIA NeMo, described in arXiv:2508.07014. A GPU-accelerated
phrase-boosting tree ("word boosting" trie) supporting CTC, RNN-T /
transducer, and attention encoder-decoder models. Off-the-shelf via NeMo,
no training required, but ties this repo to the NeMo runtime and does not
target Whisper specifically. Kept as a fallback option if the simpler
HF / CT2 approaches prove too slow at inference-time to be practical on
long-form domain audio.

### Direct usability summary

| Tool | Directly usable? | Training required? | Notes |
| --- | --- | --- | --- |
| HF `SequenceBiasLogitsProcessor` | Yes | No | Pure Python, tokenizer-aware. |
| CT2 `sequence_bias` / `prefix_bias_beta` | Yes | No | Faster than HF, needs CT2-format Whisper. |
| WhisperBiasing (TCPGen) | Research code | Yes | Frozen Whisper + trained TCPGen head. |
| NeMo TurboBias | Yes | No | Ties in the NeMo runtime; not Whisper-specific. |

**Implication for this repo:** start with either HF's
`SequenceBiasLogitsProcessor` or CT2's `sequence_bias`. Both are the
minimum-viable path to a real Stage B2 result. TCPGen and TurboBias stay in
the survey as documented alternatives, not implementation targets.

## 3. Entropy / confidence-based Whisper work — and why SUGD is different

### Hallucination detection via `avg_logprob` / `no_speech_prob`

`openai-whisper` returns `avg_logprob` (average log-probability of the
decoded tokens) and `no_speech_prob` (probability that the segment contains
no speech) per segment. Common practice, both in the OpenAI implementation
and community re-implementations, is to *reject* segments whose `avg_logprob`
falls below a threshold or whose `no_speech_prob` exceeds one — flagging
likely hallucinated output. This is a **segment-level acceptance filter**,
not a vocabulary-discovery mechanism.

### Confidence-head approaches (C-Whisper etc.)

Recent work fine-tunes a small confidence classifier on top of frozen
Whisper encoder / decoder features to produce a calibrated per-token or
per-word confidence score. Useful for downstream acceptance decisions and
for triggering human review, but the objective is *confidence calibration*,
not discovering which words in a stream are domain-specific rare terms.

### Why SUGD is not one of these

SUGD combines two signals — token-level decoder entropy **and** multi-sample
decoding disagreement across temperature / beam variations — and ranks the
resulting per-token uncertainty scores to produce a **candidate domain
glossary** without any gold transcript or pre-existing term list. That
combination and that objective (glossary construction, not
hallucination-flagging or confidence calibration) is what makes SUGD
distinct from the prior work above. The literature check found no existing
method that does this specific pairing for the specific purpose of
producing a training-free domain glossary for downstream biasing.

## 4. Summary table

| Method | Requires training | Requires pre-existing glossary | Length / capacity limits | Source |
| --- | --- | --- | --- | --- |
| Whisper `initial_prompt` | No | Yes (as input) | 224-token cap, late-position attention bias | Whisper repo; arXiv:2410.18363 |
| HF `SequenceBiasLogitsProcessor` | No | Yes (as input) | None beyond decoding cost | `transformers` docs |
| CT2 `sequence_bias` / `prefix_bias_beta` | No | Yes (as input) | None beyond decoding cost | CTranslate2 repo / Whisper PR |
| WhisperBiasing (TCPGen) | Yes (TCPGen head) | Yes (per-utterance biasing list) | Depends on TCPGen tree size | github.com/BriansIDP/WhisperBiasing |
| NeMo TurboBias | No | Yes (as input) | Trie size | arXiv:2508.07014; NeMo repo |
| Whisper `avg_logprob` / `no_speech_prob` filter | No | No | Segment-level only | Whisper repo |
| C-Whisper / confidence-head | Yes (confidence head) | No | — | Recent literature |
| **SUGD (this thesis)** | No | **No — discovers glossary from audio** | Bounded by top-N cutoff | This repo |
