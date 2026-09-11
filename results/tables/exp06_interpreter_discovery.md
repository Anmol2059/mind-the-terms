# exp06 — Does SUGD's Uncertainty Signal Track Real Interpreting Difficulty? (follow-up, not one of the 5 planned experiments)

Every other experiment in this thesis runs discovery on the Spanish
**source** speaker's audio only. EPIC v2.0 also contains the human
interpreter's own English audio, used everywhere else purely as a
scoring reference (BLEU/chrF/COMET-DA), never as discovery input. This
experiment tests SUGD's core hypothesis with a genuinely independent
signal: if Whisper's decoding entropy and multi-sample disagreement
really do track linguistic difficulty rather than an artifact of one
specific audio file, a human interpreter's own real-time English
delivery should show elevated transcription uncertainty on the same
terms our source-side discovery already flagged as hard.

## Method

For each of the 126 sessions: took the top-10 source-side SUGD
candidates (`data/glossaries/discovered/sugd/{sid}.json`, already
computed), translated each to English via NLLB (same per-term
translation technique already used for TermAcc scoring in
`exp02_discovery_fusion/score.py`), then ran SUGD's own `discover()`
function — unmodified except for a new `language` parameter, since
SUGD's method reads Whisper's decoding behavior rather than gold text
and is language-agnostic — directly on the interpreter's target-side
audio (English), producing that session's own top-20
interpreter-uncertainty candidates.

Overlap was computed at the **content-word** level, not exact string
match: an isolated Spanish word translated via NLLB comes back as a
mini-sentence ("cámara" → "the camera", "gracias" → "thank you"), not a
single token, so each source candidate's translation was split into
words, function words stripped, and the resulting content-word set
compared against the interpreter-audio candidate set. Chance baseline:
for each session, the same number of random words drawn from that
session's own interpreter-transcript vocabulary (word-frequency-matched
to the real corpus, not unrelated text), averaged over 200 draws.

## Result: overlap is *below* chance, not just indistinguishable from it

| | Value |
| --- | --- |
| Sessions | 126/126 |
| Real overlap | **143 / 1433 (9.98%)** |
| Chance-baseline overlap | **290.4 / 1433 (20.27%)** |
| Sessions where real overlap exceeded chance | 33/126 (26%) |
| Sessions where real overlap was at or below chance | 93/126 (74%) |

Real overlap is roughly **half** the chance-expected rate, consistently
across the corpus (74% of sessions individually fall at or below their
own chance baseline, not just the aggregate). This is a genuine,
directional finding — SUGD's uncertainty signal on the interpreter's own
audio does not merely fail to confirm the source-side discovered terms;
it actively avoids them more than random chance would predict.

## Reading this result honestly

This is **not** evidence that SUGD's underlying signal is meaningless —
it is evidence that this specific cross-audio comparison measures two
different things, and the difference has a plausible, coherent
explanation worth stating even though it wasn't tested directly here.
Source-side SUGD flags a term as hard because Whisper hesitates
transcribing the **original Spanish speaker's** delivery of it. A
professional human interpreter who has correctly understood and
prepared for that same term is likely to render it as **clear, fluent,
confidently-spoken English** — precisely the kind of speech Whisper
transcribes with low entropy and high multi-sample agreement. On this
reading, successful interpretation *removes* the very uncertainty
signal SUGD is built to detect, rather than preserving it: the harder a
term was for the original speaker (and thus more likely to be flagged
source-side), the more likely a skilled interpreter is to have
deliberately smoothed it into unhesitating, well-rehearsed delivery,
making it *less* likely to show up as SUGD-uncertain on the interpreter
side. Below-chance overlap is consistent with this explanation; it is
not consistent with "the signal from the two audios is simply
unrelated" (which would predict overlap near, not below, chance).

**What this does and does not undermine.** It does not challenge SUGD's
validity as implemented and evaluated throughout this thesis — every
other experiment measures SUGD's signal against downstream translation
quality on the *same* audio it was computed from, which this experiment
does not touch. It does mean SUGD's uncertainty signal should not be
read as a general-purpose proxy for "objectively difficult
terminology" independent of who is speaking and how well they've
prepared — it measures a specific model's difficulty with a specific
recording, which is exactly the framing the rest of this thesis already
uses and does not overclaim beyond.

**A natural follow-up, not attempted here**: if the "successful
interpretation masks difficulty" explanation is correct, restricting
the comparison to interpreter renditions that are independently known
to be *dispreferred* or *corrected* (EPIC's annotation layer includes
some quality/disfluency markers) should recover a positive-overlap
signal. Not tested in this pass.

## Reproducibility

`experiments/exp06_interpreter_discovery/run.py --device cuda:{0,1}
--shard {0,1} --num-shards 2`, run 2026-08-25, ~35 minutes total on two
otherwise-idle GPUs. `methods/discovery/sugd/sugd.py`'s `discover()`
extended with a `language` parameter (default `"es"`, unchanged
behavior for every other experiment in this repo) and an English
stopword list, to support pointing SUGD at English audio. Combined
shard results:
`experiments/exp06_interpreter_discovery/results/interpreter_discovery_shard{0,1}of2_2026-08-25_*.json`.
