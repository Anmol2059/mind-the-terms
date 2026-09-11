# Overnight schedule — small & base models
**Written 2026-08-31 21:53. Queue launched, detached (`setsid`), survives closing Claude.**

- **Driver:** `scripts/overnight_small_base.sh` (pid 1865904)
- **Log:** `results/logs/overnight_small_base.log`
- **Check progress:** `tail -f results/logs/overnight_small_base.log`
- **Stop everything:** `pkill -f overnight_small_base.sh`
- Only `cuda:0` is used. GPU 1 belongs to another user (`mrodriguez`, ~10 h job).
- Every step is checkpointed. Rerunning the driver resumes rather than restarting.

---

## What runs tonight, in order

The queue first waits on the jobs already mid-flight (exp23/exp26 small sweep,
exp27 chain, LoRA small chain), then proceeds.

| Order | Step | What it answers | Est. |
| --- | --- | --- | --- |
| **T1.1** | exp12 ASR-side check, **small** | Does the "already 92–99% correct" wall exist on a weak model? | ~1 h |
| **T1.2** | exp12 ASR-side check, **base** | Same, at 23.3% WER | ~45 m |
| **T1.3** | exp04 injection ablation end-to-end, **small** | **Top priority.** Does the method help where headroom exists? | ~2 h |
| **T1.4** | exp04 injection ablation end-to-end, **base** | Same on the weakest practical model | ~1.5 h |
| T2.1 | exp04 ablation, small, `sugd` glossary | Discovery comparison where headroom exists (row 02) | ~2 h |
| T2.2 | exp04 ablation, small, `ragm` glossary | Row 07 retested off large-v3 | ~2 h |
| T2.3 | exp04 ablation, small, `fused` glossary | 3-method fusion, same conditions | ~2 h |
| T2.4/5 | exp23 oracle headroom, **base** | Completes the headroom-vs-error-rate shape | ~1.5 h |
| T2.6 | Fresh unadapted baseline, **base** | Clean per-model reference point (row 01) | ~40 m |

**Tier 1 is the decision point.** If T1.1/T1.2 show baseline accuracy still
92–99% on the proposed terms, the negative result generalises and Tier 2 is
confirmatory. If it drops materially, T1.3/T1.4 are where the method finally
gets a fair test.

### Early signal from the smoke tests (3 sessions, not significant)
- `whisper-small` baseline on the proposed terms: **0.8889** vs large-v3's **0.9570**
- logit biasing moved it **+0.0556** — the first positive injection delta seen anywhere in this repo

Treat as a hint, not a result. n=3.

---

## New code written for this (the `cp` + rename variants)

| File | Purpose |
| --- | --- |
| `experiments/exp12_asr_side_push_check/run_small_base.py` | exp12, `--model` parameterised. All three arms decode through one code path so no backend difference can masquerade as an injection effect. |
| `experiments/exp04_injection_ablation/score_small_base.py` | exp04 end-to-end, `--model` parameterised. Decode → NLLB → grounded TermAcc vs interpreter reference, paired bootstrap. |
| `scripts/overnight_small_base.sh` | The queue above. |
| `experiments/exp28_fair_comparison/run.py` | Ran earlier tonight — the fair before/after. |

Both variants build on `methods/injection/small_model_apply.py` (already
model-parameterised, from exp17), following the repo convention of adding
parallel code rather than editing shared modules other results depend on.

**Known scope limit:** the **dynamic confidence-gated policy is not in the
queue.** It needs per-term COMET-Kiwi deltas measured on the target model, and
`methods/ranking/comet_kiwi_delta.py` decodes through the large-v3 path.
Transferring large-v3's ranking to another recogniser is exactly the
cross-model error exp21 warns about. Porting the ranking stage is the first
follow-up — it is the one remaining piece needed to test the *full* thesis
method on a weak model.

---

## Status table

Legend: ✅ done · 🌙 queued tonight · ⏳ running now · ⬜ not scheduled

| # | Experiment | What it tests | tiny | base | small | medium | large-v3 | Tonight | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01 | Baseline | Unadapted cascade + SeamlessM4T v2 | — | 🌙 T2.6 | ✅ | — | ✅ | 🌙 | reference point |
| 02/02b | Discovery fusion | SUGD + TF-IDF + LLM vs each alone | — | ⬜ | 🌙 T2.1/2.3 | — | ✅ | 🌙 | covered via exp04 variant on each glossary |
| 04/04b/04c | Injection ablation | Prompt / logit / dynamic | — | 🌙 T1.4 | 🌙 T1.3 | — | ✅ | 🌙 | **top priority; dynamic arm deferred** |
| 05 | Cold-start | Singleton vs recurring recall | — | ⬜ | ⬜ | — | ✅ | ⬜ | low priority, and confounded (see RECTIFICATION_PLAN P3.1) |
| 06 | Interpreter-audio discovery | SUGD on interpreter audio | — | ⬜ | ⬜ | — | ✅ | ⬜ | not model-dependent |
| 07 | RAGM | Cross-session retrieval memory | — | ⬜ | 🌙 T2.2 | — | ✅ | 🌙 | retested off large-v3 |
| 08 | Weighted fusion | Automatic fusion weights | — | ⬜ | ⬜ | — | ✅ | ⬜ | after 02 lands |
| 09 | Round-trip | es→en→es divergence | — | ⬜ | ⬜ | — | ✅ | ⬜ | moderate; not queued |
| 11 | Graph-MoE | MoE over candidates | — | ⬜ | ⬜ | — | ✅ | ⬜ | killed for noisy labels, not model strength |
| 12 | ASR-side push check | Isolates ASR-only injection effect | — | 🌙 T1.2 | 🌙 T1.1 | — | ✅ | 🌙 | **cheapest decisive diagnostic** |
| 14 | LLM-judge semantic TermAcc | Exact-match undercounting | — | ⬜ | ⬜ | — | ✅ | ⬜ | metric question; already corrected |
| 15 | LLM discovery comparison | Gemini / Claude / Qwen | — | ⬜ | ⬜ | — | ✅ | ⬜ | about the proposing LLM |
| 16 | Acoustic confusability | Cross-attention entropy | — | ⬜ | ⬜ | — | ✅ | ⬜ | superseded by 21/25 |
| 18 | Word error detection | Four confidence signals | — | ✅ | ✅ | ✅ | ✅ | — | superseded by 21 |
| 19 | Statistical rigor | FDR, labeler, judge audits | meta | | | | | ⬜ | rerun after tonight's results land |
| 20 | SUGD-lite | One-signal SUGD | — | ⬜ | ⬜ | — | ✅ | ⬜ | refuted by 21 |
| 21 | Cross-model generalization | Signal ranking across scale | ✅ | ✅ | ✅ | ✅ | ✅ | — | **done** |
| 22 | Grounded rescore | Ungrounded-candidate correction | applies automatically | | | | | — | applied to tonight's runs |
| 23 | Oracle headroom ceiling | Any operating point that helps | — | 🌙 T2.4/2.5 | ✅ | — | ✅ | 🌙 | completes the curve |
| 24 | Rendition-policy pre-test | Interpreter paraphrase prediction | model-independent | | | | | ⬜ | killed |
| 25 | Graph-structured detection | One-hop graph features | ✅ | ✅ | ✅ | ✅ | ✅ | — | **done** |
| 26 | Type-level detector (AUC) | Detection quality | ✅ | ✅ | ✅ | ✅ | ✅ | — | **done** |
| 26b | Type detector, injection test | Detector's candidates re-decoded | — | ⬜ | ⏳ | — | ✅ negative | ⏳ | running now |
| 27 | Utility-gated (D×R×C) | Brief's condition 3 | — | ⬜ | ⏳ | — | ✅ flat | ⏳ | running now |
| — | LoRA fine-tuning | Training-based ceiling | — | ⬜ | ⏳ | — | ✅ | ⏳ | chained, running |
| — | **Full pipeline on a 2nd model** | Thesis's own method off large-v3 | — | 🌙 partial | 🌙 partial | — | ✅ | 🌙 | **partial only — dynamic arm blocked on ranking port** |
| — | **exp28 fair comparison** | Honest before/after | — | — | — | — | ✅ | ✅ | **done tonight — see below** |

---

## Also completed tonight, before the queue

`results/tables/exp28_fair_comparison.md` — the fair before/after the headline
never had. Both findings are negative and both matter:

- **Part A**, same glossary, baseline vs adapted, all 7 conditions: not one
  improves. Six trend negative, one flat, and the only significant result is a
  condition getting *worse* (fused 3-method, −0.0240, p=0.023).
- **Part C**, independent discovery-blind oracle glossary: unadapted baseline
  **0.7828** — not 0.020 — and every adapted condition is significantly worse
  (−0.030 to −0.045, p from 0.0002).

The remaining questionable comparisons are catalogued in
`docs/RECTIFICATION_PLAN.md` (P0–P3), with cost estimates. The largest
outstanding item there is not compute: it is rewriting Ch.1/7/9/10 around the
corrected numbers.

---

## In the morning

```bash
tail -40 results/logs/overnight_small_base.log        # what finished
grep -E "^=== (T[12]|rc=)" results/logs/overnight_small_base.log   # step outcomes
ls -lt experiments/exp12_asr_side_push_check/results/asr_side_*.json | head
ls -lt experiments/exp04_injection_ablation/results/inject_*.json | head
```

Ask me for the summary table and I will read the results and write it up.


---

## Wave 2, launched 2026-09-01 06:43 — Option 1: NLLB-side biasing

**Motivation:** tonight's ASR-side result (Whisper logit bias, significant on
base/small) shrinks to non-significant by end-to-end TermAcc. Ch.6 names the
missing piece explicitly: nothing in this thesis ever biases NLLB's decoder,
only Whisper's. This tests whether biasing both sides (InterpretBench's
dual-sided design, Ch.8, never evaluated offline) closes the gap.

**New code:**
- `methods/injection/nllb_logit_biasing.py` — `SequenceBiasLogitsProcessor`
  on NLLB's decoder, target-side (English) terms. Verified firing correctly
  in the smoke test (changed "Mr Chairman" → "Mr President" on session 028).
- `experiments/exp29_nllb_side_injection/run.py` — 2×2 design, ASR{none,
  logit-biased} × MT{none, logit-biased}. **GPU-light: reuses tonight's
  cached ASR output, only re-decodes NLLB** (no Whisper involved).

**Queue (GPU 1, does not conflict with the original queue's T2.6 on GPU 0):**

| Step | Model | Status |
| --- | --- | --- |
| exp29, whisper-small | fused_sugd_llm | ⏳ running, pid 2014688, log `results/logs/exp29_small.log` |
| exp29, whisper-base | fused_sugd_llm | 🌙 chained, `scripts/exp29_chain.sh`, waits on the pid above |

Each ~30–40 min (NLLB-only, 4 decodes/session but no Whisper) — expect both
done within ~1.5 h of launch.

**Check:** `tail -f results/logs/exp29_small.log` then
`results/logs/exp29_chain.log`. The number that matters is
`dual_sided_gain_over_asr_only` in the written JSON: does adding MT-side bias
on top of ASR-side bias move TermAcc further, and does that delta clear
significance where the ASR-only end-to-end result didn't?
