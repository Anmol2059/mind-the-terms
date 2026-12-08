<p align="center">
  <a href="https://anmol2059.github.io/mind-the-terms/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner_dark.svg">
      <img alt="Mind the Terms: training-free glossary adaptation for interpreted speech" src="docs/assets/banner_light.svg" width="100%">
    </picture>
  </a>
</p>

<h1 align="center">Mind the Terms</h1>
<p align="center"><b>Training-Free Glossary Adaptation for Interpreted Speech</b></p>

<p align="center">
  <img alt="Anmol Guragain, UPM" src="https://img.shields.io/badge/Anmol_Guragain-UPM-0f766e?style=flat-square">
  <img alt="Santosh Dahal, UPM" src="https://img.shields.io/badge/Santosh_Dahal-UPM-0f766e?style=flat-square">
  <img alt="Sarthak Giri, Kyoto University" src="https://img.shields.io/badge/Sarthak_Giri-Kyoto_Univ.-1f4e8c?style=flat-square">
  <img alt="Ricardo de Córdoba, UPM" src="https://img.shields.io/badge/Ricardo_de_C%C3%B3rdoba-UPM-0f766e?style=flat-square">
  <img alt="Luis Fernando D'Haro, UPM" src="https://img.shields.io/badge/Luis_Fernando_D%27Haro-UPM-0f766e?style=flat-square">
</p>

<p align="center">
  <img alt="Universidad Politécnica de Madrid" src="docs/assets/logo_upm.png" height="54">
  &nbsp;&nbsp;&nbsp;
  <img alt="Graduate School of Informatics, Kyoto University" src="docs/assets/logo_kyoto.png" height="54">
</p>

<p align="center">
  <a href="https://anmol2059.github.io/mind-the-terms/"><img alt="Project page" src="https://img.shields.io/badge/Project_Page-live-0f766e?style=for-the-badge&logo=googlechrome&logoColor=white"></a>
  <img alt="Paper: after review" src="https://img.shields.io/badge/Paper-after_review-6b7280?style=for-the-badge&logo=adobeacrobatreader&logoColor=white">
  <img alt="arXiv: after review" src="https://img.shields.io/badge/arXiv-after_review-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white">
  <img alt="Submitted to ICASSP 2027" src="https://img.shields.io/badge/ICASSP-2027_(submitted)-1f4e8c?style=for-the-badge&logo=ieee&logoColor=white">
</p>

<p align="center">
  <img alt="Training-free" src="https://img.shields.io/badge/training--free-no_fine--tuning-0f766e?style=flat-square">
  <img alt="Faster than real time" src="https://img.shields.io/badge/speed-2.3%C3%97_faster_than_real_time-0f766e?style=flat-square">
  <img alt="Spanish and Italian to English" src="https://img.shields.io/badge/languages-ES%E2%86%92EN_%C2%B7_IT%E2%86%92EN-0f766e?style=flat-square">
  <img alt="Data: EPIC v2.0 and CoVoST 2" src="https://img.shields.io/badge/data-EPIC_v2.0_%C2%B7_CoVoST_2-4a5058?style=flat-square">
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776ab?style=flat-square&logo=python&logoColor=white">
  <a href="#citation"><img alt="BibTeX" src="https://img.shields.io/badge/cite-BibTeX-4a5058?style=flat-square"></a>
</p>

---

A Whisper + NLLB cascade still misses about one in five domain-term occurrences
that professional interpreters render. In most cases Whisper heard the Spanish
term correctly, and the miss happens when NLLB picks a different English word.
This repository adapts the frozen cascade to each session's terminology with no
glossary, no gold translation and no training:

1. **Discover**: Self-Uncertainty Glossary Discovery (SUGD) scores every word of
   Whisper's transcript by its token entropy and its disagreement across five
   sampled decodes. The candidates are fused with a small LLM proposer by
   reciprocal rank fusion.
2. **Rank**: each candidate is ranked by its measured effect on reference-free
   translation quality (COMET-Kiwi delta), not by recognition confidence.
3. **Inject**: a logit-level bias toward the ranked terms. On Whisper, a gate
   chooses per term between a decoding prompt and a logit bias. On NLLB, which
   is the recommended setting, the six fused terms are biased uniformly at `w=2`.

## Main results

126 Spanish-to-English sessions of EPIC v2.0, scored against professional
simultaneous interpretation. NLLB is biased at `w=2` with the six candidates
taken from the system's own ASR transcript.

| Whisper | Targeted ΔTermAcc | Independent ΔTermAcc | ΔCOMET-Kiwi |
|---|---|---|---|
| large-v3 | **+0.070** (p<.001) | −0.004 (p=.80) | −0.003 (p=.01) |
| small | **+0.058** (p<.001) | 0.000 (p=1.0) | −0.001 (p=.47) |
| base | **+0.067** (p<.001) | 0.000 (p=1.0) | 0.000 (p=.95) |

- Biasing the recognizer has no significant effect at any Whisper size, while
  biasing the translator raises TermAcc by 5.2 to 7.4 points (`w=4`).
- LaBSE and two LLM judges (Claude Sonnet 5, Gemini 2.5 Flash), which credit
  paraphrase, agree with the exact-match gain.
- The gain transfers to SeamlessM4T v2 as translator (+6.2, +4.4, +4.7 points)
  and to CoVoST 2 (0.893 → 0.951).
- LoRA fine-tuning NLLB on 100k in-domain Europarl pairs does not reach it.

## Repository layout

```
methods/
  cascade/        Whisper ASR (faster-whisper) and NLLB-200-3.3B MT wrappers
  discovery/      SUGD, LLM proposer, TF-IDF baseline, reciprocal rank fusion
  ranking/        COMET-Kiwi impact ranking (and the ASR-side WER baseline)
  injection/      prompt biasing, Whisper/NLLB/SeamlessM4T logit biasing, gate
  eval/           TermAcc, COMET-Kiwi, COMET-DA, BLEU/chrF, LaBSE, bootstrap
scripts/
  preprocessing/  builds the EPIC v2.0 Spanish-English session list
  common/         isolated term-translation cache, text normalization
experiments/      one folder per experiment, each with run.py and results/
docs/             project page (GitHub Pages)
```

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Every experiment ran on one NVIDIA RTX 6000 Ada (48 GB). Models are downloaded
from the Hugging Face Hub on first use. Set `HF_HUB_CACHE` to choose where.

**Data.** Download the EPIC v2.0 release (CC BY-NC 4.0) into `datasets/` and
extract the transcripts, recordings and metadata into `datasets/extracted/`.
Then build the session list:

```bash
python scripts/preprocessing/identify_es_en_pairs.py --require-files
```

This writes `data/eval_subset/es_en_pairs.jsonl` (126 sessions, 6.11 h).

## Reproducing the paper

Run the experiments in this order. Later ones reuse the transcripts, glossaries
and translations that earlier ones save.

| Paper | Experiment |
|---|---|
| Table 1, unadapted systems | `exp01_baseline`, `exp28_fair_comparison` (independent term list) |
| SUGD as a word-error detector (AUC) | `exp18_word_error_detection` |
| Table 2, discovery ablation | `exp02_discovery_fusion` |
| Ranking ablation | `exp03_ranking` |
| Gating, τ calibration | `exp04_injection_ablation`, `exp33_disjoint_calibration` |
| Gate on NLLB's side | `exp30_counterfactual_dual_gate` |
| Fig. 3, where to inject | `exp29_nllb_side_injection`, `exp34_headline_quality_oracle` |
| Term budget and weight sweep | `exp32_mt_sweep`, `exp36_operating_points` |
| Table 3, recommended setting | `exp37_asr_grounded_w2` |
| Where the added hits come from | `exp39_error_origin` |
| LLM judges, LaBSE | `exp40_llm_judge_w2`, `exp41_labse_semantic` |
| Fig. 4, LoRA fine-tuning | `exp35_nllb_lora_europarl` |
| SeamlessM4T v2 as translator | `exp47_seamless_mt_bias` |
| CoVoST 2 | `exp42_covost2_generalization`, `exp42b_covost2_sugd_llm` |

Each `run.py` documents its inputs, outputs and command line in its docstring,
for example:

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/exp37_asr_grounded_w2/run.py
```

Additional analyses run after submission: runtime (`exp64_runtime`), added
noise (`exp65_noise_robustness`), Italian→English on EPIC
(`exp66_italian_english`), SUGD sample count and temperature
(`exp67_sugd_sensitivity`), and discovery from the first half of a session only
(`exp68_causal_prefix`).

## Citation

```bibtex
@inproceedings{guragain2027mindtheterms,
  title     = {Mind the Terms: Training-Free Glossary Adaptation for Interpreted Speech},
  author    = {Guragain, Anmol and Dahal, Santosh and Giri, Sarthak and
               de C{\'o}rdoba, Ricardo and D'Haro, Luis Fernando},
  booktitle = {Submitted to ICASSP 2027},
  year      = {2027}
}
```

## Acknowledgments

Supported by INNOVATRAD-CM (PHS-2024/PH-HUM-52), funded by the Comunidad de
Madrid, and BRAINS (PID2024-155948OB-C52), funded by MCIN/AEI/10.13039/501100011033
and ERDF. We thank the GVIS group at the University of León for GPU access.
EPIC v2.0 is used under CC BY-NC 4.0.
