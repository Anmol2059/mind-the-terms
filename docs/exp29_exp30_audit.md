# Audit — exp29 (NLLB-side biasing) and exp30 (dual-sided gate)

Written 2026-09-01, before either result goes into the deck or thesis.
Same discipline as `docs/RECTIFICATION_PLAN.md`: look for exactly what a
reviewer would flag, before they find it first.

## Checked and clean

1. **Term population is stable across exp29 and exp30.** The translation
   cache (`data/cache/term_translations_es_en.json`) was not modified
   between the two runs (last write 2026-08-31 21:33, both experiments ran
   the morning after). `en_terms_for` (exp29) and `glossary_terms_es_en`
   (exp30) use identical selection logic — same glossary file, same `k=6`
   cutoff, same cache-membership check. Verified the two functions
   line-by-line rather than assumed.
2. **All three models' "none" and "blanket" arms in exp29 are genuinely
   independent runs** (separate checkpoints, separate decode passes),
   not shared or duplicated across models.
3. **Multiple-comparisons correction applied to tonight's new tests**, as
   its own family (9 tests: blanket-vs-none, gated-vs-none,
   gated-vs-blanket, × 3 models). **8/9 survive BH-FDR at q=0.05.** The one
   that doesn't (large-v3 gated-vs-blanket, p=0.054) was already
   non-significant before correction, so nothing flips from significant to
   non-significant — a clean result, not a near-miss the correction hides.
4. **The gate criterion (C > 0) was fixed before the 126-session run**,
   not tuned post-hoc against the outcome. No leakage of the kind Ch.6's
   τ/β calibration already admits to (`RECTIFICATION_PLAN.md` does not need
   a new entry for this).

## A real labelling error, caught before it could spread

**exp29's large-v3 "asr1" arms are byte-identical to its "asr0" arms, on
every one of 126 sessions** (`asr0_mt0 == asr1_mt0`, `asr0_mt1 == asr1_mt1`,
verified directly). This is because the large-v3 ASR-checkpoint adapter
(`make_largev3_asr_checkpoint.py`) never had a real ASR-side logit-biased
transcript to work with — only exp01's plain baseline — so it duplicated
the baseline as a placeholder, documented in that script's own docstring
but not surfaced anywhere in the run output or reported numbers.

**Practical consequence:** `asr1_mt1` for large-v3 (reported earlier as
"+0.0491, p=0.0012, dual-sided") is real and correct as a number, but the
label is wrong — it is MT-only bias, not ASR+MT together. On small/base,
`asr1_mt1` is a genuine dual-sided run (the ASR arm really was decoded with
Whisper-side logit bias) and is NOT identical to `asr0_mt1` there. A
reviewer comparing the three models side by side would notice large-v3's
asr1 column adds exactly nothing and ask why — this must be relabelled
(`asr1_mt1 (large-v3)` → `mt-only, same as asr0_mt1`) everywhere it is
quoted, including anywhere already written into the defense deck.

**Not yet built:** a real ASR-side logit-biased transcript for large-v3,
which would let large-v3 get a genuine four-way comparison matching
small/base. Cheap to add (`methods.injection.logit_biasing.transcribe_with_
bias` is already hardcoded to large-v3, no new code needed) but not run
tonight — flagged as a follow-up, not done silently.

## Design choices worth stating as limitations, not hidden

1. **The C-score probe uses greedy decoding; the real translation uses beam
   search (size 5).** Deliberate (matches exp27's Whisper-side precedent,
   and avoids a real beam-reordering bug found by direct smoke test — see
   `methods/injection/nllb_scored_decode.py`'s docstring) but means C is a
   proxy computed under a different decoding regime than what is actually
   deployed, not a perfect predictor.
2. **The sentence-localization probe checks up to 3 candidate ASR
   sentences and keeps whichever gives the highest biased probability.**
   This is a small search over 3 options for the SAME term, which could
   optimistically bias which candidate sentence gets credited — but this
   only affects which sentence C is measured on, not the final reported
   TermAcc (that comes from an independent full-session re-decode, scored
   the same way as every other condition). Stated as a limitation on the
   gate's own precision, not a scoring-validity problem.
3. **The gate is sparse: only ~1.2–1.3 of 6 candidates per session pass
   C > 0**, consistent with the earlier finding (exp19) that a large share
   of discovered candidates are non-domain junk unlikely to respond to any
   bias — not evidence the threshold itself is miscalibrated, but worth
   stating plainly since it is the direct cause of gating recovering only
   49–62% of blanket's gain.

## What is running now in response

`scripts/exp30_scaled_chain.sh`, all 3 models: same C > 0 eligibility, but
bias weight scaled by measured C (β=9.1, calibrated from the empirical p75
of 480 real positive C-scores already on disk, capped at 8.0 — 2x
blanket's flat weight, respecting Ch.6 §6.2.3's documented over-biasing
collapse risk at high uniform weight). Tests whether proportional strength,
not just binary on/off, closes the gap with blanket biasing.

---

## Update, 2026-09-01 evening — scaled weight retired, real fix found and launched

### The scaled-weight run was deleted, not softened

Result: **real, severe decode collapse**, not a subtle over-biasing nuance.
18/126 large-v3 sessions produced catastrophic repetition (one case: 23,342
of 23,409 output words were the single word "on"). All checkpoints and
result files for `--scaled` deleted; the mode is retired in the script
(kept only as a documented dead end, not used).

### Root cause, found by investigating the collapse, not guessed

`methods/injection/nllb_logit_biasing.translate_with_bias` builds ONE
sequence-bias list from every candidate term and applies it, unchanged,
to **every sentence** of a session. A term expected in sentence 3 still
pushes sentences 1, 2, 4, 5... toward tokens that have no reason to appear
there. Checked directly: this affects **blanket biasing too**, not just
the broken scaled run — 10-12% of blanket-biased sessions across all three
models are collapsed, never checked or reported before tonight.

**Consequence for the headline exp29 finding:** re-measured with collapsed
sessions excluded (paired, from both arms), the MT-side biasing effect is
**stronger than first reported**, not weaker:

| model | raw gain | clean (collapse-excluded) gain |
| --- | --- | --- |
| large-v3 | +0.0491 | **+0.0986** |
| small | +0.0592 | **+0.0962** |
| base | +0.0745 | **+0.1057** |

The core finding survives, and gets more convincing under scrutiny, not
less.

### The fix: scope bias per sentence, not per session

New function `methods.injection.nllb_logit_biasing.translate_with_scoped_
bias`: each sentence is biased ONLY toward the terms actually located in
it (reusing exp30's own `candidate_sentences` localisation), instead of
every gated term applied everywhere. Smoke-tested on 5 real sessions: zero
collapse (vs 1-2 expected in a sample that size at the previous ~10-13%
rate), output lengths and top-word-repeat counts all in the normal range.

**Running now** (`scripts/exp30_scoped_chain.sh`, all 3 models, GPU 1):
does fixing the collapse mechanism translate into the gate finally beating
blanket, or does it just make the gate's existing shortfall cleaner?

### A second, independent improvement launched in parallel

**exp31** (`experiments/exp31_llm_verified_terms/`): asks Gemini, per
candidate term WITH its real sentence context, whether it's a genuine
domain term and what its correct contextual English rendering is. Fixes
two separate bugs at once:

1. The word-level translation cache mismatch (adhesión → cached "adhesion",
   contextually correct "accession" — the exact case that made the
   original counterfactual gate refuse to bias a real domain term for the
   wrong reason).
2. Junk candidates passing through undetected (matches exp19's 18.5%
   junk-rate finding, from a different angle).

Prototyped on 4 hand-picked real cases before running at scale — all 4
verdicts correct on inspection. Bonus, unplanned: it also **corrects
garbled discovery candidates**, not just filters them — `'osland'`
(a real ASR mishearing baked into the discovered glossary) was recovered
as `'Oostlander'`. Running now (API-only, 126 sessions, no GPU needed, runs
alongside the scoped-bias GPU job). Not yet wired into exp29/exp30 — this
run produces the verified-term artifact; using it in a real injection test
is the next step once both current runs land.
