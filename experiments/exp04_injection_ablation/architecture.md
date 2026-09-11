# exp04 — Dynamic Injection vs. Fixed Mechanisms and External Baselines (Ch.7 §7.4)

See `docs/architecture.md` for thesis-level context. This is the direct
test of the thesis's central claim: adapting mechanism and strength per
term outperforms committing to one mechanism uniformly.

## What it tests

The full ablation grid defined in thesis Ch.6 §6.6.

## Conditions

| Condition | TermAcc | COMET-Kiwi | Composite | Requires training? |
| --- | --- | --- | --- | --- |
| No injection (baseline) | 0.020 | 0.521 | 0.361 | No |
| Prompt-only, fixed | TBD | TBD | TBD | No |
| Logit-only, fixed, uniform weight | TBD | TBD | TBD | No |
| Dynamic, confidence-gated (this thesis) | TBD | TBD | TBD | No |
| BR-ASR (Gong et al., 2025) | TBD | TBD | TBD | TBD |
| CB-Whisper | TBD | TBD | TBD | Yes |
| Hou et al. (Interspeech 2025) | TBD | TBD | TBD | TBD |
| DAS | TBD | TBD | TBD | Yes |

Baseline row reproduced from `experiments/exp01_baseline`.

## Method notes

- Prompt-only / logit-only fixed: `methods/injection/prompt_biasing.py`,
  `methods/injection/logit_biasing.py`, applied to every ranked candidate
  uniformly (no confidence gating).
- Dynamic: `methods/injection/dynamic_policy.py` — terms with score
  `S_i <= tau` get prompt-based biasing, `S_i > tau` get logit-level
  biasing at weight `beta * S_i`. `tau` and `beta` not yet finalized
  (thesis Ch.6 §6.3.2).
- External baselines: `methods/external_baselines/{br_asr,cb_whisper,hou_et_al,das}/`.

## Blocked on

- `tau` and `beta` values (thesis Ch.6 §6.3.2).
- Full citations/methodological detail for BR-ASR and Hou et al. (thesis
  Ch.2 §§2.7.3–2.7.4) before those two baselines can be reproduced.

## Status: Not started
