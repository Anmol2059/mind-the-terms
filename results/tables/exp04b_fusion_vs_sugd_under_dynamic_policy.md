# exp04b — Does Discovery Fusion Earn Its Complexity? (follow-up, not one of the 5 planned experiments)

> **Superseded metric — read with exp22.** Every TermAcc figure below is the
> pre-correction, *ungrounded* number. exp22 showed this population is inflated
> by candidates that never appear in the gold Spanish transcript: an
> already-English candidate survives es→en translation unchanged and then
> matches the English reference too easily. The corrected, grounded-only
> figures:
> - 0.8087 → **0.7810** (fused 3-method)
> - 0.8524 → **0.8277** (sugd alone)
>
> The correction **reorders the results table**, so
> comparisons made in this write-up may no longer hold. See
> `results/tables/exp22_grounded_rescore.md`. Kept as written for audit; the
> conclusions here are the ones drawn at the time, not the current ones.

Not one of the thesis's originally planned 5 experiments — a follow-up
comparison run this session to answer a question exp02 and exp04 left
open. exp02 (post-SUGD-fix) found SUGD alone beats the fused glossary on
TermAcc under **prompt-only** injection (0.85 vs. ~0.79-0.82). exp04's
dynamic-policy row only ever applied real per-term ranking + dynamic
injection to the **fused** glossary. This experiment closes that gap:
run the exact same ranking+dynamic-injection pipeline (τ=0.01, β=100,
top-6 ranked candidates/session) on the **SUGD-alone** glossary, and
compare directly against the already-completed fused-glossary run.

## Result: SUGD alone still wins, even under the full pipeline

| Condition | TermAcc | COMET-Kiwi | BLEU | chrF | Δ vs. baseline (p) | Degenerate |
| --- | --- | --- | --- | --- | --- | --- |
| SUGD alone + ranking + dynamic policy | **0.8524** (1374/1612) | **0.5230** | 16.66 | 58.94 | -0.0085 (p=0.1124, n.s.) | 2/126 (1.6%) |
| SUGD alone — 2-session degenerate outputs excluded | 0.8563 (n=124) | — | 16.81 | 59.13 | — | — |
| Fused + ranking + dynamic policy | 0.8087 (2055/2541) | 0.5222 | 16.34 | 58.44 | -0.0093 (p=0.128, n.s.) | 4/126 (3.2%) |
| Fused — 4-session degenerate outputs excluded | 0.8030 (n=122) | — | 16.87 | 58.83 | — | — |

**Every metric favors SUGD alone**: TermAcc higher by a wide margin
(0.85 vs. 0.81), COMET-Kiwi marginally higher (0.5230 vs. 0.5222), both
BLEU and chrF higher, and half the degenerate-session rate (1.6% vs.
3.2%). Both conditions' translation-quality cost against baseline is
statistically indistinguishable from noise (p=0.11, p=0.13).

## Reading this result honestly

This is a real, negative finding for the discovery-fusion contribution
specifically — not for the thesis's other two stages. Across every
configuration tested in this repo (prompt-only in exp02, and now the
full ranking+dynamic-injection pipeline here), **the fused glossary has
never once beaten SUGD alone on TermAcc**. The original hypothesis for
why fusion underperformed under prompt-only injection (Ch.7 §7.2 —
"fusion needs ranking to show its benefit," prompt-crowding from ~17-30
candidates overflowing Whisper's 224-token cap) does not hold up: giving
fusion the full ranking+dynamic-injection treatment, exactly the
mechanism that was supposed to let it discriminate its best candidates
from its long tail, still does not close the gap to SUGD alone.

The most likely explanation, not yet tested directly: fusion's RRF
combination pulls in TF-IDF's and the LLM-proposal method's candidates
alongside SUGD's, and those candidates may simply be lower-quality
additions on this corpus rather than genuine complementary signal — RRF
promotes anything proposed by >1 method regardless of whether that
agreement reflects real term importance or coincidental overlap (e.g.
common function-adjacent phrases both TF-IDF and an LLM might surface
for unrelated reasons). This experiment does not isolate which of
fusion's two additional methods (TF-IDF, LLM-proposal) is responsible,
or whether it's the RRF combination rule itself rather than either
individual method — a natural next follow-up, not attempted here.

**Implication for the thesis's own architecture claims**: Ch.5's central
argument for fusion ("a term proposed by more than one method
independently is more likely genuine") is not supported by this
corpus's downstream translation-quality results under any injection
configuration tested. The ranking stage (Ch.6, exp03) and the dynamic
injection policy (Ch.6, exp04) both show real, positive, well-evidenced
contributions on their own terms — this result does not undermine
either of those. It specifically challenges whether the fusion step
(Ch.5 §5.5) is pulling its weight in the full three-stage pipeline as
currently implemented (RRF, top-30 candidates), and should be reported
in the thesis as such rather than smoothed into a story where all three
stages contribute equally.

## Reproducibility

`experiments/exp04_injection_ablation/score_dynamic.py --glossary sugd`,
generalized this session (`--glossary {fused,sugd}`, `--shard`/
`--num-shards` for splitting across both GPUs). Same τ=0.01/β=100
calibration as the fused-glossary run (see
`results/tables/exp04_injection_ablation.md`'s and Ch.6 §6.3.2's
calibration caveat — real data, not yet author-confirmed final). Run
2026-08-24, 06:11-08:03, sharded 63/63 across cuda:0/cuda:1, combined via
`experiments/exp04_injection_ablation/finalize_dynamic.py`. Same
degenerate-session detection as every other condition in this repo
(3-gram repeated ≥10 times).
