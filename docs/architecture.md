# TFM Architecture

Source of truth for scope: the thesis draft in `thesis_overleaf/` (cloned
from the Overleaf project, read-only working copy — see
`main_prompt.md` for the sync convention). This file is the repo-level
translation of that draft into an implementation plan. If the two
disagree, `thesis_overleaf/` wins; update this file in the same session.

See `docs/existing_methods_survey.md` for the prior-art background behind
the injection mechanisms, and each experiment's own `architecture.md` for
per-experiment detail.

## Scope

Cascaded speech translation (ES → EN): Whisper large-v3 (ASR) →
NLLB-200-3.3B (MT), no fine-tuning of either component. Compared against
SeamlessM4T v2 as an end-to-end baseline. Evaluated on the EPIC v2.0
interpreting corpus. InterpretBench (the live Node.js system, thesis
contribution C4) is a separate deployed system and is **not** implemented
in this repo — this repo covers the offline, batch experiments of
thesis Chapters 3–7 only.

## Research question

Given the same Spanish source audio, does a training-free, three-stage
glossary architecture — discover candidate domain terms, rank them by
their *measured* effect on translation quality, and inject them through a
mechanism and strength chosen per term — close the terminology-accuracy
gap (TermAcc) that both the cascade and SeamlessM4T v2 show at baseline,
without fine-tuning either model?

## The three-stage architecture

1. **Discovery fusion (C1).** Three independent, training-free methods run
   in parallel and are rank-fused into one candidate list:
   - **SUGD** (this thesis's method) — Whisper token-level decoder entropy
     + multi-sample decoding disagreement. No gold transcript needed.
     Known limitation: cannot flag a term on its first occurrence in a
     session (nothing to have been uncertain about yet) — see
     `experiments/exp05_coldstart_analysis`.
   - **TF-IDF extraction** — frequency-based, over the ASR transcript
     text, against a background corpus.
   - **LLM-based term proposal** — proposes terms from session
     metadata/transcript-so-far, the only one of the three that can
     anticipate a term before it's ever spoken.
2. **Ranking (C2, part 1).** Each fused candidate is ranked by its
   *measured* COMET-Kiwi delta — the change in COMET-Kiwi score between a
   pipeline run with the term injected and without — not by any
   discovery-time proxy (entropy, TF-IDF score, WER). This is a deliberate
   contrast with Hou et al.'s ASR-side (WER) ranking; see
   `experiments/exp03_ranking`.
3. **Dynamic, confidence-gated injection (C2, part 2).** Per term, not
   once for the whole glossary: terms with score `S_i <= tau` get
   prompt-based biasing (Whisper `initial_prompt`); terms with `S_i > tau`
   get logit-level biasing (CTranslate2 `sequence_bias` /
   `SequenceBiasLogitsProcessor`) at a strength scaled by `beta * S_i`.
   Rationale (Ch.6): prompt biasing is documented to degrade on
   non-English source audio, so the highest-impact terms — exactly the
   ones we can't afford to get wrong — are routed to the more forceful
   mechanism. `tau` and `beta` are TBD pending Chapter 7 results.

## Systems under test

- **Cascade**: Whisper large-v3 → NLLB-200-3.3B. No fine-tuning. Whisper
  exposes token-level probabilities (feeds SUGD) and `initial_prompt`
  (feeds prompt-based injection).
- **SeamlessM4T v2**: end-to-end comparison system, same audio, same
  protocol, no glossary adaptation applied at baseline.
- **External baselines** (Ch.7 exp04, Ch.2 §2.7): BR-ASR, CB-Whisper, Hou
  et al. (Interspeech 2025), DAS — reimplemented for direct comparison
  against the dynamic injection policy.

## Dataset: EPIC v2.0

European Parliament Interpreting Corpus v2.0 (Zenodo, CC BY-NC 4.0),
downloaded to `datasets/` (7.6 GB compressed, ~21 GB uncompressed,
gitignored). This thesis uses only the **Spanish-source → English-target**
pairs, identified from corpus metadata (not derivable from directory
structure — EPIC is trilingual with interpretation in multiple
directions). The fixed evaluation subset is **130 speeches, ~6.3 hours**;
every number in Chapter 7 and the Chapter 1 headline baseline is computed
on this subset. Identifying the ES→EN pair set is a one-time, versioned
step — see `scripts/preprocessing/` — not recomputed per experiment.

Transcripts carry EPIC-specific annotation conventions (mispronunciation,
truncation, filled/short/long pauses, unintelligible spans) that must be
normalized away before scoring or they inflate error rates as transcription
artifacts rather than real ASR/MT errors. Normalization is in
`methods/eval/normalization.py` and is applied identically to system output
and reference before any metric.

## Evaluation protocol

Every result is scored on five metrics, combined into one composite:

- **COMET-DA** — reference-based neural MT quality metric.
- **COMET-Kiwi** — reference-*free* QE metric. Treated as the single most
  honest metric in the protocol, because EPIC's references are live
  interpreter output (paraphrased, compressed, deliberately non-literal),
  which penalizes reference-based metrics for not mimicking one
  interpreter's stylistic choices. COMET-Kiwi is also the exact signal
  driving Stage 2 ranking — ranking and evaluation deliberately share a
  metric so the ranking stage optimizes for what Chapter 7 actually
  reports, not a merely-correlated proxy.
- **TermAcc** — proportion of domain terms correctly rendered vs. the
  interpreter reference. The metric this thesis is actually about: cascade
  and SeamlessM4T both score ~0.02–0.03 at baseline despite plausible
  BLEU/chrF/COMET, i.e. general fluency is fine, terminology is the
  failure mode.
  - Composite weighting formula: TBD.
- **BLEU / chrF** — retained for comparability with the wider MT
  literature; not treated as primary given the interpreter-reference
  mismatch above.

## Experiment plan (thesis Chapter 7)

One folder per experiment under `experiments/`, matching Ch.7 exactly:

| Folder | Ch.7 section | Tests | Status |
| --- | --- | --- | --- |
| `exp01_baseline` | 7.1 | Cascade vs. SeamlessM4T v2, no adaptation | **Done** — numbers in `results/tables/` |
| `exp02_discovery_fusion` | 7.2 | Fused discovery vs. each of SUGD/TF-IDF/LLM alone, ranking+injection held fixed | TBD — needs rank fusion finalized (Ch.5 §5.5) |
| `exp03_ranking` | 7.3 | COMET-Kiwi-delta ranking vs. unranked vs. ASR-side (WER, Hou et al. style), discovery+injection held fixed | TBD — needs Hou et al. method confirmed (Ch.2 §2.7.4) |
| `exp04_injection_ablation` | 7.4 | Dynamic policy vs. prompt-only fixed vs. logit-only fixed vs. 4 external baselines | TBD — needs `tau`/`beta` finalized, BR-ASR/Hou et al. citations confirmed |
| `exp05_coldstart_analysis` | 7.5 | First-occurrence vs. repeat-occurrence TermAcc, SUGD alone vs. fused | TBD — needs first/repeat labeling of eval subset |

Each experiment folder has its own `architecture.md` (design, before code),
a `config.yaml`, and a `results/` subfolder. See `results/tables/` for
committed, thesis-ready output tables — one per experiment, updated as
each moves from TBD to done.

## Data flow

```
datasets/                          (EPIC v2.0 zips, gitignored, downloaded)
  → scripts/preprocessing/         (extract, identify ES->EN pairs, build eval-subset manifest)
data/eval_subset/                  (130-speech manifest + first/repeat-occurrence labels, gitignored)
data/processed/                    (16 kHz mono resampled audio + normalized transcripts, gitignored)

  → methods/cascade/               (Whisper large-v3 -> NLLB-200-3.3B)
  → methods/seamlessm4t/           (SeamlessM4T v2)
       → experiments/exp01_baseline/

  → methods/discovery/{sugd,tfidf,llm_proposal}/  → data/glossaries/discovered/{method}/
  → methods/discovery/fusion.py                   → data/glossaries/discovered/fused/
       → experiments/exp02_discovery_fusion/

  → methods/ranking/comet_kiwi_delta.py, asr_side_wer.py
       → experiments/exp03_ranking/

  → methods/injection/{prompt_biasing,logit_biasing,dynamic_policy}.py
  → methods/external_baselines/{br_asr,cb_whisper,hou_et_al,das}/
       → experiments/exp04_injection_ablation/

  → data/eval_subset/ (occurrence labels) → experiments/exp05_coldstart_analysis/

  → methods/eval/{comet_da,comet_kiwi,term_acc,bleu_chrf,composite,normalization}.py
       (used by every experiment above)

experiments/*/run.py
  → experiments/*/results/
  → results/logs/<experiment>/<timestamp>/{run.log,config.yaml}   (gitignored)
  → results/tables/, results/figures/                              (committed, thesis-ready)
```

## Repo conventions

- Always work inside `venv/` (see `main_prompt.md`). `requirements.txt` is
  updated in the same session as any new dependency.
- `main_prompt.md` at the repo root is the single source of truth for
  current session context. Gitignored, updated at the end of every session.
- Every experiment folder has its own `architecture.md`, written *before*
  any code there, updated in the same session as any design change.
- Logs are per-run and timestamped, never overwritten. `config.yaml` is
  copied alongside each run's log.
- `thesis_overleaf/` is a working clone of the actual Overleaf thesis
  project. Treat it as read-mostly reference for scope/methodology; if you
  edit thesis prose there, push back to Overleaf explicitly (not silently).

## Deviations from the initial handoff

**2026-08-23** — Repo scope was rewritten from an ASR-only,
prompt-vs-logit-vs-SUGD comparison (WER/CER/TermAcc on Whisper alone) to
match the actual thesis scope pulled from Overleaf: a cascaded ASR+MT
pipeline vs. SeamlessM4T v2, evaluated with a COMET/TermAcc/BLEU/chrF
composite on EPIC v2.0, with the three-stage discovery/ranking/injection
architecture described above. Nothing was implemented under the old scope
(all four `stage_*` folders were design stubs only), so this was a clean
rewrite, not a migration. The old `docs/existing_methods_survey.md` prompt-
vs-logit-biasing survey (Sections 1–2) remains directly relevant to
`methods/injection/`; its Section 3 (why SUGD is novel) remains directly
relevant to `methods/discovery/sugd/`.
