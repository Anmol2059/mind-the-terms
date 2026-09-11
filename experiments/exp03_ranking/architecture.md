# exp03 — Ranking Stage Effect (Ch.7 §7.3)

See `docs/architecture.md` for thesis-level context.

## What it tests

Whether ranking candidates by *measured* COMET-Kiwi delta
(`methods/ranking/comet_kiwi_delta.py`) outperforms two alternatives,
holding the fused candidate list and injection mechanism fixed:

- **Unranked** — candidates injected in fusion-step order.
- **ASR-side ranking** — WER-based proxy, following Hou et al.'s approach
  (`methods/ranking/asr_side_wer.py`), i.e. ranking by how hard a term is
  for the recognizer rather than by its downstream translation impact.

## Conditions

| Ranking condition | TermAcc | COMET-Kiwi | Composite |
| --- | --- | --- | --- |
| Unranked (fusion order) | TBD | TBD | TBD |
| ASR-side ranking (WER, Hou et al. style) | TBD | TBD | TBD |
| COMET-Kiwi delta ranking (this thesis) | TBD | TBD | TBD |

## Blocked on

Full citation and methodological detail for Hou et al. (Interspeech 2025)
not yet confirmed (thesis Ch.2 §2.7.4) — needed before their ranking
approach can be reimplemented faithfully in
`methods/ranking/asr_side_wer.py`.

## Status: Not started
