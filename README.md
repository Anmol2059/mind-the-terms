# Glossary Adaptation

[![MSc Thesis](https://img.shields.io/badge/MSc%20Thesis-UPM%20ETSIT-6d1a36)](https://github.com/Anmol2059/Glossary_Adaptation)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue)](https://www.python.org/)
[![Status](https://img.shields.io/badge/status-experiments%20complete-brightgreen)](#experiments)

Training-free glossary adaptation for cascaded speech translation
(Spanish → English), evaluated on the EPIC v2.0 professional-interpreting
corpus. Part of Anmol Guragain's MSc thesis (Master en Ingeniería de
Telecomunicación, SSR) at ETSIT, Universidad Politécnica de Madrid.

Two systems under test, neither fine-tuned:

- **Cascade** — Whisper large-v3 (ASR) → NLLB-200-3.3B (MT)
- **SeamlessM4T v2** — end-to-end comparison system

Both score plausibly on general translation quality but miss a large share
of domain terminology (TermAcc 0.7828 cascade / 0.4944 end-to-end against
an independent, discovery-blind term list). This repo implements and
evaluates a three-stage architecture that closes part of that gap without
training either model:

1. **Discovery fusion** — three independent, training-free methods
   (Self-Uncertainty Glossary Discovery — this thesis's own method, based
   on Whisper's token-level entropy and multi-sample disagreement —
   TF-IDF extraction, and LLM-based term proposal) rank-fused into one
   candidate glossary.
2. **Ranking** — candidates ranked by their *measured* COMET-Kiwi delta
   when injected, instead of a discovery-time or ASR-side proxy.
3. **Dynamic, confidence-gated injection** — each candidate routed to
   prompt-based biasing (Whisper `initial_prompt`) or logit-level biasing
   (`sequence_bias`), at a strength set by its measured impact.

Injecting the resulting glossary into NLLB's decoding raises terminology
accuracy by 5.3–7.5 points, consistently and significantly, across three
Whisper scales (large-v3, small, base) — without touching either model's
weights. The same glossary injected into Whisper's own decoding gives no
measurable gain, which is itself one of the thesis's findings.

## Repository layout

```
experiments/    one folder per experiment: config, run script, cached results
methods/        shared code: discovery, ranking, injection, evaluation
models/         model wrappers (gitignored — weights are downloaded, not committed)
scripts/        figure generation, one-off analysis
data/           evaluation manifest and derived glossaries (raw EPIC v2.0 audio/text is not redistributed — see Dataset)
results/        aggregated tables, figures, and run logs
docs/           architecture notes, prior-art survey, experiment status
configs/        shared run configuration
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Experiments

One folder per experiment under [`experiments/`](experiments/), with a
corresponding write-up in [`results/tables/`](results/tables/). The core
pipeline, in the order the thesis presents it:

| Experiment | Tests |
| --- | --- |
| [`exp01_baseline`](experiments/exp01_baseline/) | Cascade vs. SeamlessM4T v2, no adaptation |
| [`exp02_discovery_fusion`](experiments/exp02_discovery_fusion/) | Fused discovery (SUGD + TF-IDF + LLM) vs. each method alone |
| [`exp03_ranking`](experiments/exp03_ranking/) | COMET-Kiwi-delta ranking vs. unranked vs. ASR-side (WER) ranking |
| [`exp04_injection_ablation`](experiments/exp04_injection_ablation/) | Dynamic confidence-gated policy vs. fixed mechanisms |
| [`exp05_coldstart_analysis`](experiments/exp05_coldstart_analysis/) | First- vs. repeat-occurrence TermAcc (SUGD's cold-start limitation) |
| [`exp19_statistical_rigor`](experiments/exp19_statistical_rigor/) | Benjamini–Hochberg correction across all 39 significance tests reported |
| [`exp22_grounded_rescore`](experiments/exp22_grounded_rescore/) | Restricting TermAcc to candidates grounded in the source transcript |
| [`exp23_weak_asr_headroom`](experiments/exp23_weak_asr_headroom/) | Oracle-glossary ceiling vs. a deployable error detector |
| [`exp26_type_failure_detection`](experiments/exp26_type_failure_detection/) | Type-level ASR failure detection across the Whisper scale ladder |
| [`exp_finetune_baseline`](experiments/exp_finetune_baseline/) | LoRA fine-tuning check, at a small data budget, against the training-free result |

The remaining experiments (`exp06`–`exp33`) are follow-up checks, ablations,
and dead ends worth keeping a record of — see [`results/tables/`](results/tables/)
and [`docs/plan.md`](docs/plan.md) for the full list and status of each.

## Dataset

[EPIC v2.0](https://zenodo.org/records/13856205) (European Parliament
Interpreting Corpus), distributed under CC BY-NC 4.0 and not redistributed
here. Download it separately into `datasets/` (gitignored). Only the
Spanish→English pairs are used: **126 sessions, 6.11 hours**. The
evaluation manifest is [`data/eval_subset/es_en_pairs.jsonl`](data/eval_subset/es_en_pairs.jsonl);
see [`docs/dataset.md`](docs/dataset.md) for the full breakdown.

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — full system design
- [`docs/existing_methods_survey.md`](docs/existing_methods_survey.md) — prior-art survey behind the injection mechanisms
- [`docs/plan.md`](docs/plan.md) — experiment status and scope decisions
- [`docs/dataset.md`](docs/dataset.md) — corpus and evaluation-subset detail

The full thesis write-up is not included in this repository.
