# Thesis Plan & Status

Checklist view of everything the thesis (`thesis_overleaf/`) still needs,
split by who does it: this repo (experiments), the author (decisions only
the author can make), or explicitly out of scope here (InterpretBench
live-system work, thesis prose). Last full re-sync with Overleaf:
2026-08-23 (multiple pushes that session — see git log in
`thesis_overleaf/` for the full history of what changed and why).

Re-sync: `cd thesis_overleaf && git pull` (needs an Overleaf git token —
Account Settings → Git integration — the remote currently has one embedded
by request; treat `thesis_overleaf/.git/config` as sensitive).

## RIGHT NOW (last updated 2026-08-27, ~21:05) — exp12 complete, exp11 written up, one open question for the user

Session `tfm-1c`, worked autonomously overnight per explicit user
authorization. Full detail in `main_prompt.md`'s SESSION HANDOFF section
(2026-08-27 ~21:00) -- that's the source of truth, this is the checklist.

- [x] exp12 (ASR-side push check, new) -- all 9 discovery-method
      glossaries, checked against EPIC's gold Spanish transcript directly,
      no MT/interpreter in the loop. Write-up:
      `results/tables/exp12_asr_side_push_check.md`. **Headline finding**:
      the thesis's own best config (`fused_sugd_llm`) shows ZERO
      measurable ASR-side effect from injection -- baseline is already
      95.7% correct on these terms. Downstream gains most plausibly come
      from translation-side lexical choice, not ASR error correction.
- [x] Real bug found + documented: 0-51% of candidate terms across
      glossaries are English/malformed, not Spanish, injected unchanged
      (no translation step in `score.py`). Worst in the thesis's own
      headline config (47%) and `llm_proposal` (51%).
- [x] exp11 (Graph-Routed MoE) write-up -- `results/tables/exp11_graph_moe.md`.
      Real, rigorously negative (permutation test proves the underlying
      per-term measurement is noise, not just "router didn't learn").
- [x] Oracle-glossary (0.020/0.030) provenance -- fully resolved and
      verified: hardcoded `THESIS_REPORTED` dict, never computed in this
      repo. See main_prompt.md's RESOLVED section.

- [ ] **Push exp12 + exp11 to Ch.7** (mechanical, follow the exp07/exp09
      pattern exactly: new subsection, new table, cite the write-up,
      descriptive commit) -- a fresh session can do this directly.
- [ ] **Ch.3's oracle-glossary TODO -- do NOT touch without the user's
      answer first.** Touches the thesis's single most-quoted number
      (0.020/0.030, cited in Ch.1/7/8/9/10). Correct text is drafted in
      main_prompt.md. **Open question for the user**: rebuild an oracle
      glossary now (method already proposed: EPIC topic metadata, 3-8
      terms/session, curated blind to discovery output) as a small new
      experiment, or just state the gap in Ch.3 without rebuilding for
      now? Ask, don't guess.

## Superseded: ## RIGHT NOW (last updated 2026-08-27, ~18:26) — exp12 ASR-side push check, running unattended overnight

Owned by session `tfm-1c`. User has gone to sleep, explicitly authorized
this session to keep working autonomously. Full detail in
`main_prompt.md`'s RIGHT NOW section (that's the source of truth for the
standing plan — read it before touching this experiment).

**exp11 (Graph-Routed MoE) was killed mid-run and NOT completed** — a
permutation test showed per-term COMET-Kiwi deltas are noise-dominated
(70% of variance is session-level decoding instability, not per-term
signal); 3 different "smart gating" ideas (per-term, per-session cheap
features, graph-shape features) all came back with no exploitable signal.
Labels preserved at `experiments/exp11_graph_moe/results/expert_deltas_fused_sugd_llm_PARTIAL60_*.json`
(60/126 sessions, 360 term labels) — reusable, not wasted, just not a
working router. Do not resume exp11's Stage A/B/C without new evidence
that the underlying per-term measurement noise problem is solved.

**exp12 (new, in progress)**: checks whether injection improves ASR
directly against EPIC's gold Spanish transcript — no MT, no interpreter
reference. This is the check that should have existed from experiment
one; every prior result (exp02-09) only measured success at the very end
of the cascade. Covers all 9 discovery-method glossaries. Real bug found
while building it: 48% of LLM-proposal's candidate terms are English or
malformed, not Spanish, and get injected into the Spanish prompt/logit
bias unchanged (no translation step in `score.py`'s `load_glossary_terms`)
— silently present in every LLM-proposal-derived result in the thesis.

- [ ] exp12 running, ~9 glossaries x 3 conditions x 126 sessions, cheap
      (~13-30s/session depending on GPU contention). ETA several hours.
- [ ] Once landed: compute grounded-term recall per condition, write up
      `results/tables/exp12_asr_side_push_check.md`.
- [ ] If push shows a real ASR-side effect: build the interpreter-audio
      follow-up (already scoped, agreed with user) — boost the
      interpreter's OWN English audio with the confirmed-helpful terms
      (translated + cosine-expanded via the already-validated NLLB
      embedding module), check against the interpreter's own transcript.
      Expect a smaller effect than source-side per exp06's finding
      (interpreter audio's uncertainty signal doesn't track source
      uncertainty well — interpreters often already resolve hard terms
      cleanly). Every piece needed already exists in this repo.
- [ ] If push shows NO real ASR-side effect: that's the honest finding
      (matches exp07/exp09/killed-exp11's pattern tonight) — write it up,
      do NOT build the interpreter-audio follow-up on an unconfirmed
      premise.

**Also queued for later, not urgent**: add real, verified citations
found tonight to `references.bib` and Ch.2 — España-Bonet et al. 2017
(NMT encoder embeddings), Mihalcea & Tarau 2004 (TextRank), Zha 2002
(mutual reinforcement), Alexandridis et al. 2023 ICASSP (gated selective
biasing — direct prior art for the "leave-alone" idea, verify before
citing further), Huber & Waibel (prompt-vs-dedicated-biasing comparison,
directly relevant to Ch.6's mechanism choice), PHRASED (Wang et al. 2025,
phrase-dictionary biasing for speech translation specifically).

## Superseded: ## RIGHT NOW (last updated 2026-08-27, ~13:50) — exp11 Graph-Routed MoE

Owned by session `tfm-1c`. Full narrative in `main_prompt.md`'s RIGHT NOW
section (bugs found, validation done, citations verified) — this is the
checklist view only.

**Numbering note**: this is **exp11**, deliberately not exp09. exp09
(round-trip as a *discovery signal*, RRF-fused into the glossary) and exp10
(phoneme recovery) remain reserved below and are owned by peer session
`tfm-d8`. exp11 uses round-trip divergence as a *routing feature*, which is a
different question — both can land in Ch.7 without colliding.

- [x] Coordinate ownership with all 5 concurrent peer sessions (SendMessage).
- [x] Verify whether per-term COMET-Kiwi labels were persisted anywhere.
      **They were not** — exp03 discards them, exp04's `score_dynamic.py`
      saves only tier counts. The gate's "free training data" premise was
      wrong; labels must be measured from scratch.
- [x] `methods/embeddings/nllb_term_embeddings.py` — frozen-NLLB term vectors,
      disk-cached. Sanity check passes (translation 0.910 / related 0.830 /
      unrelated 0.457 mean cosine).
- [x] `methods/graph/term_graph.py` — TextRank centrality + Zha (2002) mutual
      reinforcement over a term graph (embedding cosine + sentence-bounded
      co-occurrence). Validated against synthetic ground truth.
- [x] `methods/routing/roundtrip.py` — ES→EN→ES round-trip divergence, the
      signal for *confidently wrong* transcriptions SUGD structurally cannot see.
- [x] `methods/routing/moe_gate.py` — the four experts, feature extraction, and
      the one trained component (multinomial logistic regression).
- [x] `methods/routing/moe_apply.py` — applies prompt-tier and logit-tier in a
      SINGLE decode, so the deployed action matches the measured label.
      `dynamic_policy.py` / `logit_biasing.py` deliberately left untouched.
- [x] Smoke-test everything; 4 real bugs found and fixed (see `main_prompt.md`).
- [ ] **Stage A running now** — `measure_expert_deltas.py`, both shards,
      launched ~13:44, ~2h/shard. Progress:
      `experiments/exp11_graph_moe/results/.checkpoint_expert_deltas_fused_sugd_llm_shard{0,1}of2.json`
      (63 each). Produces the repo's first persisted per-term labels.
- [ ] Stage B — `train_gate.py`, grouped-by-session CV. Headline metric is
      **realized mean delta**, not routing accuracy.
- [ ] Stage C — `score_moe.py`, full 126 sessions, same metric set as every
      other Ch.7 condition. Compare against SUGD+LLM+dynamic (TermAcc 0.8444,
      COMET-Kiwi 0.5267) and SUGD-alone+dynamic (0.8524 / 0.5230).
- [ ] Write up `results/tables/exp11_graph_moe.md`; push to Ch.6 (architecture)
      and Ch.7 (numbers); add the 4 verified citations to `references.bib`.

**Report the real number either way.** exp07 (RAGM) is the precedent: a
well-motivated architecture that did not work, written up honestly. exp11 may
land the same way, and that is an acceptable outcome.

## DONE 2026-08-26 ~20:47: exp08 automatic fusion-weight optimization

Result: automatic search did NOT rediscover "drop TF-IDF entirely" —
prefers a small nonzero weight (w_tfidf=0.25), beating w=0 by the
largest margin in the sweep, though 0.25/0.5/0.75 cluster too closely
(within 0.002 COMET-Kiwi on n=40) to call a precise optimum. Held-out
validation (86 disjoint sessions): TermAcc=0.8254, COMET-Kiwi=0.5109,
p=0.1556. A real, if modest, correction to this session's earlier
"just drop TF-IDF" framing. Written up in
`results/tables/exp08_weighted_fusion.md`, pushed to
`thesis_overleaf/chapters/chapter7.tex`, commit `89af513`.

**5+ concurrent peer sessions were active on this repo simultaneously
tonight** (tfm-1c, tfm-ed, tfm-7b, tfm-d8, tfm-71, this session tfm-14)
— a real identity/ownership collision occurred on exp08 itself (tfm-d8
independently claimed the same result), resolved via direct
SendMessage rather than both pushing. **A fresh session should check
`ListAgents` before touching anything** — this machine runs unusually
many concurrent Claude sessions on this exact repo.

**Graph-Routed Mixture-of-Experts for glossary injection is being built
by peer session tfm-1c under `experiments/exp11_graph_moe/`** (not
exp09 — exp09/exp10 were separately reserved for round-trip-consistency
and phoneme-recovery by another session/user instruction). Do not
duplicate this. Real correction tfm-1c found and this session verified
independently: per-term COMET-Kiwi deltas are **not persisted anywhere**
in exp03/exp04c/exp07/exp08's result files (`score_dynamic.py` only
saves session-level `n_prompt_tier`/`n_logit_tier` counts, never the
per-term scores or strings) — the "free training labels already exist"
premise in earlier handoffs this session was wrong; any gate-training
approach needs fresh per-term-per-expert delta measurement.

## DONE 2026-08-27 ~16:53: exp09 round-trip consistency — fully closed out

Both shards finished (63/63 each). Result: real negative, worse than
SUGD+LLM on every metric — TermAcc 0.8169 (vs 0.8444), COMET-Kiwi 0.5201
(vs 0.5267), quality cost moved from clearly non-significant (p=0.34) to
borderline (p=0.0656). Root cause identified, not just observed: round-
trip divergence flags *any* translation inconsistency, with no built-in
preference for domain-relevant vocabulary — ordinary paraphrase variation
("entonces," "bien") triggers it as readily as genuine terminology
errors, the same class of problem TF-IDF had via a different mechanism.
Concrete next step flagged, not attempted: use round-trip as a
*confirming* signal for candidates already proposed by SUGD/LLM-proposal
rather than an independent discovery source.

Written up in `results/tables/exp09_roundtrip.md`, pushed to
`thesis_overleaf/chapters/chapter7.tex` (new §7.6-equivalent section
after RAGM, before Analysis), commit `98f9be8` — same commit also
applied tfm-1c's exp19 FDR correction to the RAGM significance claim
(see their audit, `results/tables/exp19_statistical_rigor.md`). **This
piece is fully closed out.** No further action needed on exp09/exp10 —
exp10 (phoneme-based recovery) was queued but not started; given exp09's
negative result and the same underlying "no domain-relevance filter"
concern likely applies to a phoneme-based signal too, worth deciding
with the user whether it's still worth building before starting it.

## Superseded: IN PROGRESS 2026-08-27 ~14:00: exp09 round-trip consistency (this session, confirmed identity "tfm-d8" to peers, see collision note above)

Owned by this session, confirmed directly with tfm-1c (exp11 is a
genuinely different question and doesn't overlap). Targets a real,
verified blind spot: SUGD's entropy/multi-sample-disagreement signals
both require the model's own probability mass to be spread out or
unstable across resamples — a model that is *confidently wrong* (sharply
peaked wrong answer, stable across resamples) triggers neither signal.
Round-trip consistency (translate to English, back to Spanish, diff
against the original transcript) probes translation consistency instead
of decoding confidence, catching a different failure signature.

**Built**: `methods/cascade/nllb_mt.py`'s new `translate_back_to_spanish`
(separate cached tokenizer instance for the reverse direction, never
mutates the shared forward-translation tokenizer every other experiment
in this thesis depends on). `methods/discovery/roundtrip/roundtrip.py`
(difflib word-level alignment, same technique SUGD already uses;
candidates ranked by word length as a simple stopword-adjacent
heuristic). `experiments/exp09_roundtrip/discover.py` (full 126-session
pass, ~15 min, reuses exp01's already-computed ASR+MT, no new forward
decode). `experiments/exp09_roundtrip/make_fusion_glossary.py`
(RRF-fuses SUGD+LLM+roundtrip into
`data/glossaries/discovered/fused_sugd_llm_roundtrip/`, replacing
TF-IDF's old slot). Extended `score_dynamic.py`/`finalize_dynamic.py`'s
`--glossary` choices.

**Status**: smoke-tested clean, full 126-session scoring launched on
both GPUs (~14:05, standard checkpoint+retry wrapper) alongside peer
session tfm-1c's exp11 job — coordinated, real headroom on both GPUs
(~37GB free each), no collision expected. Check
`experiments/exp04_injection_ablation/results/.checkpoint_dynamic_fused_sugd_llm_roundtrip_tau0.01_beta100.0_shard{0,1}of2.json`
(target 63/63 each). **Compare against**: SUGD+LLM+dynamic (TermAcc
0.8444, COMET-Kiwi 0.5267, current best) and SUGD-alone+dynamic (TermAcc
0.8524, COMET-Kiwi 0.5230). Once both shards done:
`python experiments/exp04_injection_ablation/finalize_dynamic.py --glossary fused_sugd_llm_roundtrip --tau 0.01 --beta 100.0 --num-shards 2`.
Write up `results/tables/exp09_roundtrip.md`, push to Ch.7 (and
possibly Ch.5, alongside the SUGD cold-start discussion, depending on
what it shows) — report the real result either way, same convention as
exp07/exp08.

**exp10 (phoneme-based recovery) — not started**, queued after exp09,
same "confidently wrong" motivation via a different mechanism (acoustic
rather than semantic/translation-based).

## Superseded: RIGHT NOW (2026-08-25, ~19:00) — advisor feedback drives the next round

Luis (advisor) reviewed the session's results and gave concrete, actionable
feedback, now driving the next set of experiments:

1. **TF-IDF's failure was predictable** (needs a large, relevant background
   corpus — this thesis's is neither), and he flagged that we should be
   **automatically** learning fusion weights rather than hand-dropping
   TF-IDF. **exp07 (RAGM) is DONE** — see below, real negative result.
   **exp08 (automatic weighted-fusion optimization) is now running** —
   weighted RRF (`methods/discovery/fusion.weighted_rank_fusion`),
   calibrating the TF-IDF weight on a held-out 40-session split, validating
   on the disjoint 86-session remainder (not circular). Check
   `experiments/exp08_weighted_fusion/results/`.
2. **He wants real numbers with significance**, not qualitative claims —
   a real gap was found while fixing this: the previously-reported
   "SUGD+LLM is best" claim never had a formal baseline-vs-injected TermAcc
   significance test (only the COMET-Kiwi *cost* was tested, which is a
   different question). Being computed now
   (`/tmp/.../termacc_significance.py` in a prior session's scratchpad —
   re-derive if picking this up fresh; check
   `results/tables/exp04c_sugd_llm_dynamic.md` for whether this landed).
   **First attempt had a real methodology bug** (averaged per-session
   TermAcc ratios instead of the thesis's own pooled/occurrence-weighted
   convention) — caught before reporting anything to the advisor, fixed,
   rerun. Don't trust a "session-mean" TermAcc number anywhere against
   this thesis's other reported numbers without checking which averaging
   convention was used.
3. **Two real-time ideas from Luis**, both about catching *confidently
   wrong* transcriptions — a failure mode SUGD structurally cannot detect
   (entropy and multi-sample disagreement both stay low when a model is
   fully committed to a wrong answer, not just uncertain; verified this
   directly against the existing Bradbourn/Bradburn worked example, where
   SUGD's catch only worked because the model wasn't fully confident).
   Planned as **exp09 (round-trip consistency)** and **exp10
   (phoneme-based recovery)**, in that order:
   - **exp09**: translate ASR output to English then back to Spanish via
     NLLB (already loaded, no new model), align against the original
     Spanish transcript (same difflib technique SUGD already uses
     internally), flag high-divergence words as a new discovery signal.
     Fuse with SUGD+LLM (replacing TF-IDF's slot) via RRF, score through
     the same ranking+dynamic pipeline as every other condition tonight.
     Not yet built as of this update.
   - **exp10**: frozen phoneme-recognition model + phoneme-to-grapheme
     step, flagging words where the phonetic path disagrees with
     Whisper's word-level output. Higher build risk (new model
     dependency, and every model load tonight has hit severe shared-disk
     contention, 10-30+ min per load) — deferred until exp09 lands.
   - **Also flagged, not yet built**: a cross-model disagreement signal
     reusing `methods/seamlessm4t/` (already in this repo, already
     evaluated) as a second, architecturally-different ASR system —
     catches the same "confidently wrong" blind spot via an independent
     model instead of a different mechanism on the same model. Worth
     building if exp09/exp10 land and there's still time.
4. **Multiple evaluation metrics** — Luis flagged single-metric (COMET-Kiwi)
   dependency as a weak point. Not yet started: sentence-transformers
   cosine similarity as a second metric would be fast (no training,
   re-scores existing mt_output pairs) but hasn't been built this session.
5. **Graph-based fusion, considered and set aside for now**: read up on
   GraphRAG and graph mutual reinforcement (Zha et al. 2002) as a
   principled fix for RAGM's exact failure (event-membership was too
   coarse a relevance signal; a bipartite session↔term graph with mutual
   reinforcement would let relevance emerge from actual shared vocabulary
   instead of a category label) — a real, well-grounded next architecture,
   but user chose to prioritize Luis's concrete requests (1-4 above) first
   tonight. Worth returning to.

**exp07 (RAGM) result, DONE**: cross-session retrieval memory (pooling
discovered terms across sessions of the same EPIC parliamentary event)
does not help — worst COMET-Kiwi of any dynamic-policy condition tested,
only one with a significant quality cost, and the singleton-term
cold-start gap got *wider* (7.35pts) not narrower vs. SUGD alone (5.33pts)
or 3-method fusion (5.51pts). Written up honestly with plausible
mechanisms, pushed to Ch.7. See `results/tables/exp07_retrieval_memory.md`.

## Earlier update (2026-08-25, ~02:55)

**Both of the prior session's major follow-up experiments are now
complete, no compute-bound work remains queued.** K-fold cross-validated
LoRA comparison: mean COMET-Kiwi delta -0.0066 ± 0.0002 across 5 folds,
0/5 significant — a much stronger, cross-validated version of the
original single-split "no effect" finding. SUGD+LLM (2-method) fusion
under ranking+dynamic injection: highest COMET-Kiwi (0.5267) and least
significant quality cost (p=0.34) of any dynamic-policy configuration in
the thesis, but not a clean sweep — SUGD alone still wins TermAcc
(0.8524 vs. 0.8444) and has half the degenerate-repetition rate. Both
written up and pushed to `thesis_overleaf/` (Ch.9 and Ch.7
respectively). See `main_prompt.md`'s two most recent DONE sections for
full numbers and reasoning.

**What's left is not compute-bound**: pulling the now-large set of
individual Ch.7 findings (exp01-05 plus exp02b/exp04b/exp04c follow-ups)
into one coherent narrative, and the author-decision list below. A fresh
session should start there.

## Prior update (2026-08-24, ~15:27)

**Fusion ablation — DONE** (see below). **All 5 originally-planned
experiments (exp01-exp05) are done.** Author-blocked items (external
baselines, composite formula) remain blocked — not something more
compute fixes.

**NEW, running now (retrying on GPU contention)**: the real headline
candidate — SUGD+LLM (2-method) fusion, dropping TF-IDF, through the
full ranking+dynamic-injection pipeline. Ties together tonight's two
findings (ranking+dynamic beats fixed mechanisms; SUGD+LLM fusion beats
the current 3-method fusion) into one test: is this the thesis's actual
best configuration? Launched ~15:26 right as another user's job filled
both GPUs — both shards OOM'd on attempt 1, retrying automatically via
`run_dynamic_shard_with_retry.sh` (30s intervals, checkpoint-resuming).
See `main_prompt.md` for full details and the finalize command.

## Earlier update (2026-08-24, ~09:56)

**exp05 cold-start analysis — DONE, pushed to Ch.7 (commit `2a70dc1`)**.
Confirms the cold-start limitation directly (both conditions ~5.3-5.5
points worse on singleton terms) and shows fusion does NOT close the
gap — second independent piece of evidence (alongside the SUGD-vs-fused
dynamic-policy result) that fusion isn't earning its complexity. All 5
of the thesis's originally-planned experiments are now done.

**Fusion-ablation — DONE, pushed to Ch.7 (commit `adbcc57`)**. Clean
diagnosis: TF-IDF's candidates are specifically responsible for fusion's
underperformance (worst of 4 conditions, only significant quality cost,
p=0.0038); LLM-proposal is fine (matches/beats SUGD alone, p=0.65, best
of 4). RRF combination rule itself isn't the problem. See
`main_prompt.md` for full numbers and the actionable Ch.9 implication.

**DONE: SUGD-alone through the full ranking+dynamic-injection pipeline.**
Answer to the question exp02 left open: **SUGD alone still beats fused
on every metric**, even under the exact ranking+dynamic-injection
treatment that was supposed to let fusion show its advantage — TermAcc
0.8524 vs. 0.8087, COMET-Kiwi 0.5230 vs. 0.5222, half the degenerate
rate. A real, honest negative finding for the discovery-fusion stage
specifically (ranking and dynamic injection both remain solid positive
results on their own). Written up and pushed to Ch.7, commit `de55b00`.
See `main_prompt.md`'s "RIGHT NOW" section for full numbers.

**exp04's dynamic-policy row (fused glossary) — DONE, pushed to Ch.7 (commit `046efe6`)**.
Beats both fixed-mechanism rows on COMET-Kiwi (0.5222, highest), only
non-significant quality cost (p=0.128), lowest degenerate-repetition
rate (3.2% vs. 10.3%); sits between the two fixed rows on TermAcc
(0.8087), not a clean sweep. See `main_prompt.md`'s "RIGHT NOW" section
for the full numbers and the calibration caveat (real data, not yet
author-confirmed final).

**Logit-only-fixed clean rerun — DONE, ~05:13.** Confirmed the earlier
flag's finding was real (numbers moved only slightly: TermAcc
0.7787→0.7788, COMET-Kiwi 0.5146→0.5137, degenerate count 13→12/126).
Pushed as commit `f621755`. **exp04 is now fully closed out for all 3
internal conditions** — only the 4 external baselines remain TBD.

Earlier context (superseded by the above, kept for the crash/calibration
history — see `main_prompt.md` for the full story):
**exp04's dynamic-policy row — IN PROGRESS**, tau=0.01/beta=100,
calibrated against a real 26-session/156-term probe (stratified across
the full 12-418s duration range), not guessed. Full 126-session run
launched on cuda:1 ~20:00. See `main_prompt.md`'s "RIGHT NOW" section,
item 5, for the complete calibration story (including a first attempt
with tau=0.0/beta=500 from only 18 terms, correctly rejected by the user
as too thin a sample and killed before producing output). Pushed the
calibration + reasoning to thesis Ch.6 §6.3.2, commit `2666647`,
explicitly flagged as a first pass pending author confirmation. Also
fixed a real bug found while calibrating: `methods/ranking/comet_kiwi_delta.py`
silently ran COMET scoring on CPU whenever passed a `"cuda:N"` device
string (exact-match bug); fixed to `.startswith("cuda")` — this affected
the already-completed exp03 comet_delta run too (still correct, just
slower than necessary). Also added `MAX_LOGIT_WEIGHT=2.5` as a hard
safety clamp in `methods/injection/dynamic_policy.py`, motivated by a
real finding during calibration (3 of 26 sessions showed session-level
COMET-Kiwi instability that would otherwise map to runaway weights).

exp03 and exp04 are fully done and pushed (see updates below). The only
active work is **exp02's rescore against the SUGD-fix'd glossaries**,
assigned to peer session `tfm-7b`. If you're picking this up fresh, check
`ListAgents` for `tfm-7b` (or any other peer) before launching anything —
two Claude sessions have been working this repo concurrently and
collided once already (see `main_prompt.md`'s "RIGHT NOW" section for the
full story). Check `ps aux | grep -E "score.py|exp03_ranking|rerun_sugd"`
and `experiments/*/results/` for fresh timestamps to see what's actually
still running vs. done.

1. **exp02 discovery-fusion scoring** — `experiments/exp02_discovery_fusion/score.py --device cuda:0`,
   all 4 conditions (sugd, tfidf, llm_proposal, fused) sequentially, all
   126 sessions each, on GPU0. Writes to `experiments/exp02_discovery_fusion/results/{condition}_<timestamp>.json`.
2. **exp03 ranking (unranked + WER)** — `experiments/exp03_ranking/run.py --conditions unranked,wer --device cuda:1`,
   126 sessions each, on GPU1. Writes to `experiments/exp03_ranking/results/`.
3. **LoRA fine-tuning baseline (NEW, not one of the 5 thesis experiments — an
   additional comparison point)** — `experiments/exp_finetune_baseline/train_lora.py`,
   sharing GPU1 with job 2 via `CUDA_VISIBLE_DEVICES=1` (confirmed fine,
   GPU1 has 49GB, both jobs together use ~19GB). Trains a LoRA adapter on
   Whisper large-v3 using 20 sessions / 7 minutes of audio (the only EPIC
   sessions short enough to fit Whisper's 30s window without chunking —
   see `experiments/exp_finetune_baseline/split.py`). This directly
   answers the "how do we compare against fine-tuning" question: does
   this thesis's zero-training glossary injection get close to what a
   small amount of real in-domain LoRA fine-tuning buys.

**New bug found and fixed mid-run (2026-08-23, ~13:54)**: `experiments/exp_finetune_baseline/run.py`'s `transcribe_lora` called `transformers.WhisperForConditionalGeneration.generate()` directly on full-length audio — silently truncates to the first 30 seconds (Whisper's fixed native input window), no error or warning. Caught because corpus BLEU/chrF collapsed to near-zero (0.10/11.03) despite individual outputs *reading* as fluent, on-topic translations — the giveaway was hypothesis/reference word-count ratio (0.14 overall; some sessions had 600+ reference words against ~60-word hypotheses). Fixed via the same chunk-and-concatenate approach used for the earlier SeamlessM4T fix. Re-running now.

**Update 2026-08-23, ~17:05-17:50**: `methods/injection/logit_biasing.py`
was already fixed (see above, chunked). `methods/discovery/sugd/sugd.py`
was fixed this session too (same chunk-and-concatenate pattern). Verified
the actual impact before fixing: **84% of the 126 eval-subset sessions
run past 30s** (median 136.5s, max 1512s) — a real, large completeness
gap, not a theoretical edge case, so decided to fix and rerun rather than
document-and-accept. **Rerun completed cleanly ~17:50** across both GPUs
via new script `experiments/exp02_discovery_fusion/rerun_sugd.py` (reuses
cached tfidf/llm_proposal, only recomputes sugd+fusion), all 126
sessions, no errors. Re-verified Ch.5's multi-method agreement stat
against the fixed data: **31.6% (398/1260)**, was 32.7% (412/1260) — a
modest change, doesn't affect the section's conclusion. Pushed to Ch.5,
commit `9c87d42`. **exp02's TermAcc/COMET-Kiwi scoring still needs a
rescore against the fixed glossaries** — assigned to peer session
`tfm-7b` (two Claude sessions are working this repo concurrently this
session, coordinated via `SendMessage`/`ListAgents` — see
`main_prompt.md`'s "RIGHT NOW" section for the full collision/coordination
story before assuming you're the only session active). Check
`experiments/exp02_discovery_fusion/results/` for fresh timestamps before
treating this as still pending.

**Also this session**: exp03's `comet_delta` condition and exp04's full
126-session run both completed and were pushed to Ch.7 by the peer
session (commits `c967c24`, `7919b86`, `f4fb5de`) — exp03's three-way
ranking table is done (this thesis's own comet_delta ranking method has
the highest COMET-Kiwi AND the only statistically non-significant cost,
p=0.317 vs 0.012/<0.0001); exp04 confirmed the degenerate-repetition
finding at full scale (13/126 sessions, 10.3%, catastrophic repetition
loops at weight=1.5; excluding those, BLEU matches prompt-only almost
exactly). See `main_prompt.md` for full numbers.

**Real results so far (2026-08-23):**

exp03 unranked + WER conditions (126 sessions each, both significant vs.
baseline): unranked TermAcc=0.7898 (1702/2155), COMET-Kiwi=0.5148,
delta=-0.0167 (p=0.012); WER-ranked TermAcc=0.7879 (1698/2155),
COMET-Kiwi=0.5064, delta=-0.0250 (p<0.0001). **WER-ranking did slightly
worse than no ranking at all** on both metrics — direct support for the
thesis's argument against ASR-side ranking proxies. `comet_delta`
condition running now (GPU1, `--limit 60` to bound the expensive
per-term double-decode cost) to complete the three-way comparison.

exp02 SUGD condition (126 sessions): TermAcc=0.8063 (995/1234),
COMET-Kiwi=0.5146, delta=-0.0169 (p<0.0001, significant). Injecting
SUGD's own discovered candidates recovers them well (81% recall) but at
a small, statistically real overall translation-quality cost. tfidf,
llm_proposal, fused conditions still running.

exp_finetune_baseline (LoRA vs. baseline, 106-pair held-out): after
fixing a long-audio truncation bug (see below), COMET-Kiwi 0.4878
(baseline) vs. 0.4815 (LoRA), delta=-0.0063, **not significant** (p=0.28).
7 minutes of training data moved nothing measurably. Written up in
`results/tables/finetune_comparison.md`, pushed to thesis Ch.9.

**Queued, not yet launched:**
- The cross-domain generalization check and compute-cost table (see
  below) — waiting on exp02's `fused` condition to finish.
- The "cross-domain generalization" check discussed with the user
  (TermAcc broken down by EPIC's `topic_domain` metadata, using data
  already in `data/eval_subset/es_en_pairs.jsonl` — no new compute
  needed once exp02's `fused` condition scoring lands, just a groupby).
- A compute-cost comparison table (training-free inference time, already
  have `elapsed_sec` everywhere, vs. LoRA training time once
  `train_lora.py` finishes) for the ICASSP-framing discussion the user
  asked about.

## Overall thesis structure (10 chapters)

- [x] Ch.1 Introduction — updated with fully-reproduced exp01 numbers (both arms)
- [x] Ch.2 State of the Art — draft complete; all 3 baseline citations now verified real papers (was the last real blocker here)
- [x] Ch.3 Dataset and Evaluation Methodology — draft complete; composite formula still TBD (only remaining Ch.3 gap)
- [x] Ch.4 System Architecture — draft complete; exact inference config + hardware still TBD
- [x] Ch.5 Glossary Discovery (C1) — draft complete; SUGD parameters (5 samples, temp 0.7, difflib alignment, flat-average) and RRF fusion method (k=60) now filled in and implemented
- [x] Ch.6 Ranking and Dynamic Injection (C2) — draft complete; Hou et al. mischaracterization corrected (trained scorer, not raw WER); delta-computation procedure + tau/beta still TBD
- [ ] Ch.7 Experiments and Results — §7.1 (baseline) fully reproduced both arms; §7.2 discovery-fusion done (SUGD-fix-rescored); §7.3 ranking (exp03) done, all 3 conditions; §7.4 injection ablation (exp04) done for all 3 internal rows (external baselines still TBD, author decision); §7.4.2 SUGD-vs-fused-under-dynamic-policy done; §7.5 exp05 cold-start done; §7.6 analysis write-up still TBD (blocked only on the external-baseline decision now)
- [ ] Ch.8 InterpretBench (C4) — system is built; diagrams/screenshots not yet attached, live evaluation not yet run — **not done in this repo**, see below
- [ ] Ch.9 Discussion, Limitations, Future Work — blocked on Ch.7 results; read in full 2026-08-23, no new actionable items beyond what's already tracked here
- [x] Ch.10 Conclusions — present, read in full, consistent with current state; revisit once Ch.7/9 land

## This repo's job: run the Chapter 7 experiments

- [x] **exp01_baseline** — **Both arms fully reproduced** end-to-end over all 126 pairs. Found and fixed two real bugs: (1) `methods/cascade/nllb_mt.py` — NLLB-200-3.3B silently drops later sentences on multi-sentence input; (2) `methods/seamlessm4t/seamless_m4t.py` — OOM on audio >~300s (EPIC speeches run to 700s+). Headline: cascade now leads SeamlessM4T v2 on every metric — reversed from thesis-reported. Pushed to `thesis_overleaf/` Ch.1/Ch.7. See `results/tables/exp01_baseline.md`.
- [~] **exp02_discovery_fusion** — discovery done (all 4 glossary types, all 126 pairs, pushed to Ch.5 as validation stats: 32.7% multi-method agreement, real Bradbourn/turquía+adhesión examples) — **but computed from SUGD's pre-fix, 30s-truncated data**; SUGD rerun in progress (see "RIGHT NOW" above), Ch.5 stats need re-verification once it lands, and TermAcc/COMET-Kiwi scoring below (already done with the old glossaries) probably needs rescoring — 84% of sessions were affected. Injection mechanisms now exist (`methods/injection/`). **Scoring run already done** — holds injection fixed at prompt-only biasing (dynamic policy's τ/β still unset, so this isolates discovery method as the sole variable, matching Ch.7 §7.2's own "holding ranking and injection fixed" requirement). A real bug was found and fixed building this: TermAcc was checking Spanish glossary terms against the English hypothesis/reference (0/0 every time) — glossary terms now translated to English via NLLB before scoring.
- [x] **exp03_ranking** — **all 3 conditions done, three-way table complete, pushed to Ch.7 (commit `c967c24`)**. unranked TermAcc=0.7898/COMET-Kiwi=0.5148 (p=0.012); WER TermAcc=0.7879/COMET-Kiwi=0.5064 (p<0.0001, slightly worse than unranked — anti-ASR-proxy evidence); comet_delta (this thesis's own method) TermAcc=0.7912/COMET-Kiwi=0.5401 (p=0.317, **not significant** — highest COMET-Kiwi of the three AND the only statistically indistinguishable-from-noise cost). Note the WER-ranking condition is a simplified proxy, not a faithful Hou et al. reimplementation (their real method is a trained scorer network — see thesis Ch.2 §2.7.4 correction) — documented as such in the module.
- [x] **exp04_injection_ablation** — **all 3 internal conditions done and verified: "No injection", "Prompt-only, fixed" (=exp02 fused), "Logit-only, fixed, weight=1.5", and "Dynamic, confidence-gated" (τ=0.01/β=100). Pushed to Ch.7, commits `7919b86`/`f4fb5de`/`046efe6`/`f621755`.** Logit-only (clean, verified rerun): TermAcc=0.7788, COMET-Kiwi=0.5137, BLEU=14.63, p=0.0082; 12/126 sessions (9.5%) catastrophic degenerate repetition. Dynamic: TermAcc=0.8087, COMET-Kiwi=0.5222 (highest of any injection condition), BLEU=16.34, **p=0.128 (only non-significant cost)**, 4/126 (3.2%) degenerate — beats both fixed rows on COMET-Kiwi/significance/failure-rate, sits between them on TermAcc. τ/β calibrated against real measured data this session, explicitly flagged as not yet author-confirmed final. Only the 4 external baselines (BR-ASR, CB-Whisper, Hou et al., DAS) remain TBD, blocked on the reimplement-vs-cite decision (see "Author decisions needed" below).
- [x] **exp04 dynamic policy on SUGD-alone glossary (not one of the 5 original experiments — a follow-up comparison identified this session)** — **DONE, pushed to Ch.7, commit `de55b00`.** SUGD alone (TermAcc=0.8524, COMET-Kiwi=0.5230, p=0.1124, 1.6% degenerate) beats fused (TermAcc=0.8087, COMET-Kiwi=0.5222, p=0.128, 3.2% degenerate) on every metric, under the identical τ=0.01/β=100 ranking+dynamic-injection pipeline. **Settles the question**: discovery fusion, as currently implemented (RRF, top-30), does not earn its complexity under any injection configuration tested in this thesis — a real negative finding specific to the fusion stage, does not extend to ranking (exp03) or dynamic injection (exp04's fused row), both of which remain solid positive results. Follow-up not attempted: isolating which of fusion's 2 additional input methods (TF-IDF, LLM-proposal) or the RRF rule itself is responsible.
- [x] **fusion-ablation (SUGD+TF-IDF-only vs. SUGD+LLM-only), not one of the 5 original experiments** — **DONE, pushed to Ch.7, commit `adbcc57`.** Clean diagnosis: SUGD+LLM-proposal matches/beats SUGD alone on every metric (best, least-significant quality cost of any of 4 conditions, p=0.65); SUGD+TF-IDF is the *worst* of all 4 conditions (lowest COMET-Kiwi, only conventionally significant quality cost, p=0.0038). Isolates the cause of fusion's underperformance: TF-IDF's candidates specifically, not the RRF rule (which combines SUGD+LLM fine) and not LLM-proposal. Actionable implication flagged for Ch.9: a 2-method SUGD+LLM fusion outperforms the current 3-method design in every configuration tested this session.
- [x] **exp05_coldstart_analysis** — **DONE, pushed to Ch.7, commit `2a70dc1`.** Bucketed terms by occurrence count (singleton=exactly once, recurring=2+) rather than literal chronological order, since SUGD scores each session non-causally in this offline setup (Ch.5 §5.2.2's own clarification) — required zero new inference, recomputed the per-term breakdown from exp02's already-scored results. Confirms the cold-start limitation directly (SUGD alone: 0.8113 singleton vs 0.8646 recurring; fused: 0.7715 vs 0.8266) and shows fusion does NOT close the gap — second independent piece of evidence (with the SUGD-vs-fused-under-dynamic-policy result) that fusion isn't earning its complexity.
- [x] **exp04c: SUGD+LLM (2-method) fusion under ranking+dynamic injection, not one of the 5 original experiments** — **DONE 2026-08-25, pushed to Ch.7, commit `4a0ea62`.** Combines the session's two strongest findings (2-method fusion beats 3-method; dynamic policy beats fixed mechanisms) into one test. Result: highest COMET-Kiwi (0.5267) and least significant quality cost (p=0.3436) of any dynamic-policy configuration tested in the thesis, but SUGD alone still wins TermAcc (0.8524 vs. 0.8444) and has half the degenerate-repetition rate (1.6% vs. 3.2%) — a genuine tradeoff, reported honestly rather than resolved into a single winner. Third independent piece of evidence (with exp02b, exp04b) that TF-IDF doesn't earn its complexity in discovery fusion.
- [x] **K-fold (K=5) cross-validated LoRA fine-tuning comparison, not one of the 5 original experiments** — **DONE 2026-08-25, pushed to Ch.9, commit `0aca4ad`.** User explicitly requested this after correctly challenging the original single-split comparison as too thin a basis for a "no significant effect" claim. Result: mean COMET-Kiwi delta -0.0066 ± 0.0002 across 5 folds (range -0.0063 to -0.0069), **0/5 folds significant**. Std two orders of magnitude smaller than the effect size — decisive confirmation the original null finding is a real property of fine-tuning at this data scale, not an artifact of which sessions got used for training.
- [ ] Ch.7 §7.6 Analysis write-up — blocked on all of the above; not code, goes back into `thesis_overleaf/`

Engineering prerequisites — all core plumbing is now done:
- [x] Extract EPIC v2.0, identify ES→EN pairs (126 pairs, 6.11h)
- [x] `methods/eval/` — normalization, TermAcc, BLEU/chrF, COMET-DA, COMET-Kiwi all verified on real data; composite is a labeled placeholder only
- [x] `methods/cascade/` + `methods/seamlessm4t/` — both implemented, both bugs found and fixed, both fully reproduced on all 126 pairs
- [x] `methods/discovery/{sugd,tfidf,llm_proposal}/` + `fusion.py` — all implemented and run on all 126 pairs. SUGD required two real bug fixes: (1) Whisper's byte-level BPE tokens don't concatenate into correct UTF-8 text when joined as strings ("señor" → "seãor") — fixed by decoding each word's token-ID span via the tokenizer instead of string-joining token pieces; (2) 30s-audio-truncation bug (see "RIGHT NOW" above), fixed 2026-08-23, full rerun in progress via `experiments/exp02_discovery_fusion/rerun_sugd.py`.
- [x] `methods/ranking/{comet_kiwi_delta,asr_side_wer}.py` — implemented, running now (see "RIGHT NOW" above)
- [x] `methods/injection/{prompt_biasing,logit_biasing,dynamic_policy}.py` — implemented and verified on a real case (see below). `dynamic_policy.py` requires real tau/beta to run for real (still TBD), but its plumbing (mechanism routing, weight scaling, combined-decode logic) is done.
- [x] `methods/eval/significance.py` — generic paired bootstrap over per-utterance metric arrays (complements `scripts/common/metrics.paired_bootstrap`, which is WER-specific), used for exp02/exp03's vs-baseline significance testing.
- [~] `experiments/exp_finetune_baseline/` — LoRA fine-tuning comparison, NOT one of the thesis's 5 planned experiments, added as an additional ICASSP-facing comparison point per user request. Training in progress (see "RIGHT NOW"); `run.py` (scoring) written but not yet run, waiting on the trained adapter. Found `_load_model` in `methods/cascade/whisper_asr.py` didn't accept `"cuda:N"` device strings (CTranslate2-specific bug, unrelated to LoRA) — fixed, affected exp02/exp03 too before the fix.

## Author decisions needed (blocking — not something to guess at in code)

- [~] **Threshold τ and scaling constant β** (Ch.6 §6.3.2) — **calibrated 2026-08-23 (tau=0.01, beta=100) against a real 156-term/26-session probe, pushed to Ch.6 (commit `2666647`); full dynamic-policy run DONE and pushed to Ch.7 (commit `046efe6`)** — beats both fixed-mechanism internal baselines on COMET-Kiwi/significance/failure-rate. Still explicitly flagged in both chapters' prose as a first data-informed calibration, not author-confirmed final — worth an explicit author sign-off.
- [ ] **COMET-Kiwi delta computation procedure at scale** (Ch.6 §6.1.2) — per-utterance and aggregated, or a cheaper approximation than running the full pipeline once per candidate term. Blocks `methods/ranking/comet_kiwi_delta.py`.
- [ ] **Composite score weighting formula** (Ch.3 §3.3.5) — confirmed via direct test that equal-weighting is NOT it (0.262/0.305 vs. reported 0.361/0.381).
- [ ] **Exact inference config** (Ch.4 §4.3) — this repo's actual choices (beam_size=5, temperature=0.0 for cascade/seamless; 5 samples/temp 0.7 for SUGD) are implemented and documented in code + pushed to Ch.4/Ch.5, but not yet explicitly confirmed by the author as final.
- [ ] **Hardware details** (Ch.4 §4.4) — this machine has 2× NVIDIA RTX 6000 Ada, 49GB each, not the "single GPU, 24GB" the thesis currently states — worth reconciling if the published Ch.1 numbers came from different hardware.
- [ ] **exp04 baseline strategy**: reimplement BR-ASR/CB-Whisper/Hou et al./DAS from scratch (now known to be substantial — all four require training their own components), or use their papers' reported numbers directly per Ch.7's own "reported recognition behavior" phrasing for CB-Whisper.

**Resolved this session (no longer blocking):**
- ~~Rank fusion method~~ → RRF (k=60), implemented in `methods/discovery/fusion.py`, pushed to Ch.5.
- ~~SUGD hyperparameters~~ → 5 samples, temp 0.7, difflib alignment, flat 0.5/0.5 combination, implemented in `methods/discovery/sugd/sugd.py`, pushed to Ch.5.
- ~~BR-ASR citation~~ → Gong et al., Interspeech 2025, DOI 10.21437/Interspeech.2025-326, verified against the ISCA archive PDF directly.
- ~~Hou et al. citation~~ → Hou et al., Interspeech 2025, DOI 10.21437/Interspeech.2025-646, verified against the ISCA archive PDF directly. **Also corrected a real mischaracterization**: the thesis previously described their method as "ranks by WER" — it's actually a trained scorer network; WER is only their evaluation metric. Corrected throughout Ch.2/Ch.6/Ch.7.
- ~~DAS author-attribution discrepancy~~ → confirmed Tran et al. (not Tomanek et al.) directly against arXiv:2501.12501.
- ~~CTranslate2 sequence_bias availability~~ → confirmed NOT present in the released package (checked directly against `Whisper.generate()`'s signature); implementation uses `transformers.SequenceBiasLogitsProcessor` instead, as the thesis itself already names as a fallback. Pushed to Ch.6.

**New empirical evidence this session (worked example, pushed to Ch.6):**
Real EPIC utterance, baseline mis-transcribes "Bradbourn" (a real MEP surname, confirmed 3x in the reference) as "Bradburn." SUGD's multi-sample disagreement independently caught both spellings during discovery. Prompt-based biasing with the fused glossary corrected it cleanly. Logit-level biasing with the same glossary, swept uniform weight 0.5-4.0, found no stable middle ground — weak weights left it uncorrected, weight 4.0 caused a degenerate repetition loop ("señoras" x hundreds) unrelated to the target term. Direct empirical support for the thesis's own argument against flat/uniform logit biasing.

## Luis F. D'Haro's Overleaf review comments (addressed 2026-08-23)

Professor review comments across Ch.3, 4, 5, 6 were addressed directly in
`thesis_overleaf/` (see git log 2026-08-23 for the individual commits per
chapter). Most were fixable immediately (missing descriptions, unclear
scope, unstated metric scales) or answerable with a real measurement run
in this repo. A few surfaced genuine open items, tracked here:

- [ ] **Oracle term list for baseline TermAcc** (Ch.3 §3.3.3) — the exp01
  baseline TermAcc numbers (0.020/0.030) need a term list that predates
  Chapter 5's discovery stage (discovery is being evaluated, not a
  precondition for evaluating the unadapted baseline). How that oracle
  list was/will be constructed is now flagged as an explicit TODO in
  Ch.3 rather than left unstated. Needs an answer before exp01's TermAcc
  can actually be computed (currently `null` in this repo's results).
- [ ] **Translation-side (NLLB) boosting** — this thesis boosts ASR only,
  never NLLB's decoder. Now explicitly scoped as a deliberate choice in
  Ch.6, with the untested hypothesis stated plainly (fixing the Spanish
  transcript addresses most of the failure) and DuTerm named as a
  trained-approach precedent for the alternative. Real future-work item,
  not blocking anything in this repo's current experiment plan.
- [ ] **Combined-mechanisms ablation condition** (prompt-then-logit
  sequentially, not one-or-the-other per term) — added to Ch.6's ablation
  design as a condition Chapter 7 should report; not yet implemented in
  `methods/injection/` (currently only supports per-term either/or via
  `dynamic_policy.py`).
- [ ] **False-positive rate** and **average re-ranked-candidate count**
  metrics — added to Ch.6 as metrics Chapter 7's tables should report
  alongside TermAcc/COMET-Kiwi; not yet implemented in `methods/eval/`.
- [ ] **Multi-model LLM proposal robustness** (query >1 LLM, keep
  agreement) and **n-best-list vs. temperature-sampling** for SUGD's
  disagreement signal — both noted as reasonable alternatives/future work
  in Ch.5, neither implemented (current implementation: 1 model, 1
  greedy + 5 temperature samples).
- [ ] **Morphological matching** (plurals, conjugations, gender agreement)
  — TermAcc and every discovery method currently match exact strings post-
  normalization; a proposed/discovered term in dictionary form will not
  match an inflected form actually spoken. Noted as a real limitation in
  Ch.5, not fixed.

## Explicitly not done in this repo (Ch.8 InterpretBench, C4)

InterpretBench is a separate, already-built Node.js/Next.js system (author confirmed it's built separately) — this repo covers the offline Ch.3–7 batch experiments only. Nothing to do here.

- [ ] Attach InterpretBench architecture diagram, UI screenshots, LLM dashboard screenshot to Ch.8
- [ ] Run the InterpretBench live evaluation (Ch.8 Table 8.3) + qualitative interpreter session
- [ ] Ch.9 §9.2.1 generalization note — write once Ch.7 lands

## Suggested order (updated 2026-08-23)

1. ~~Extract EPIC v2.0, build eval-subset manifest~~ — done
2. ~~Implement `methods/eval/`~~ — done
3. ~~Implement `methods/cascade/` + `methods/seamlessm4t/`, reproduce exp01~~ — done, both arms
4. ~~Implement discovery methods + fusion, run on full corpus~~ — done, all 126 pairs
5. ~~Implement `methods/injection/{prompt_biasing,logit_biasing,dynamic_policy}.py`~~ — done, verified on a real case (Bradbourn worked example).
6. **Next**: `methods/ranking/asr_side_wer.py` (not blocked — simple WER-based proxy) and `comet_kiwi_delta.py` (blocked on the delta-computation-at-scale decision, but a first-pass per-utterance version could be built now to unblock exp02 scoring sooner).
7. Run exp02's actual scoring (discovery conditions x TermAcc/COMET-Kiwi) — the first genuinely new Chapter 7 quantitative result since exp01.
8. Push the remaining author-decision list (τ/β, composite formula, delta-computation procedure, exp04 baseline strategy) to the user — each answer unblocks one specific remaining piece.
