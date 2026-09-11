# exp26 — Session-adaptive detection of word types the ASR fails on

**The most promising architecture result in this repo so far**, and the first
one that connects the error-detection half of the thesis to the glossary half.
Reported with its weaknesses, which are real.

## Where it came from

exp25 measured, at every model scale, that same-word-type consistency out-lifts
temporal adjacency as an error predictor (2.79 > 2.30 on `tiny`, … 12.07 >
11.15 on `large-v3`). When Whisper fails on a word type it fails on it
**consistently within the session**. That is the behaviour of rare domain
terminology — and it is what SUGD was built to find, by a less direct route.

So: stop detecting failed *words*, detect failed *types*. Rank the word types
in a session by how likely the ASR is getting that type wrong; the top-k is a
glossary — session-adaptive, label-free, no LLM, no oracle. exp23's oracle
glossary is built from gold error labels and establishes a ceiling; **this is
the deployable thing that ceiling was measuring.**

## Result: type-level detection, all five scales

| model | type error rate | detector AUC | best trivial (rarity) | paired gain |
| --- | --- | --- | --- | --- |
| tiny | 16.9% | 0.8616 | 0.7417 | +0.1209 [+.105,+.136] |
| base | 10.6% | 0.8662 | 0.7297 | +0.1358 [+.111,+.160] |
| small | 5.7% | 0.8884 | 0.7141 | +0.1760 [+.148,+.202] |
| medium | 4.0% | 0.8907 | 0.6900 | +0.2025 [+.166,+.231] |
| large-v3 | 3.0% | 0.9125 | 0.5847 | **+0.3302** [+.277,+.380] |

Every gain has a **paired session-cluster CI excluding zero**, against the
trivial baseline that the rest of this thesis (exp18, exp19, exp24) has
repeatedly shown is the one that matters. The advantage over rarity *grows* as
the model gets stronger: on `large-v3` rarity is nearly useless (0.585) because
strong models get most rare words right, and only a confidence-based signal
knows which ones they missed.

## Head-to-head with SUGD, `large-v3`, same 126 sessions, same budget

| method | precision@6 |
| --- | --- |
| SUGD (thesis method) | 0.128 |
| **exp26 type detector** | **0.396** |
| random choice | 0.030 |

**3.1× SUGD** at identifying types the ASR actually gets wrong, with
recall@6 = 0.659 — two thirds of a session's failed types found in six picks
out of ~127 candidate types.

This is not "we beat SUGD at its own job" and must not be written that way.
SUGD proposes terminology for MT, and exp12 already showed ASR is 92–99%
correct on what SUGD proposes. That is exactly the point: **injection had no
headroom because the proposed terms were already right.** This detector
proposes terms that are actually wrong — the same population exp23's oracle
glossary encodes.

## The weakness, stated plainly

Precision@6 measured against "is an error" **overstates glossary usefulness**.
Inspection of the actual top-6 picks shows roughly a third are high-frequency
parliamentary boilerplate — `gracias` is picked in 44 of 126 sessions, `senor`
37, `presidente` 28 — which are useless as glossary entries whether or not they
are misrecognised. This is the same failure exp19 caught in the LLM judge
(6 of 20 audited "terms" were not terminology).

**A hypothesis I tested and was wrong about:** I expected this to be a
max-aggregation artifact, since a type with 20 instances gets 20 chances at a
high score. It is not. Mean aggregation (AUC 0.8991, prec@6 0.343) and an
expected-max frequency correction (0.8992, 0.347) are both *worse* than max
(0.9146, 0.396), and the boilerplate persists under all three. Those words
genuinely carry high decoder uncertainty.

A corpus document-frequency filter fixes relevance at a real cost:

| max df kept | types/session | prec@6 | recall@6 | example picks |
| --- | --- | --- | --- | --- |
| none | 127 | 0.396 | 0.659 | gracias, senor, presidente |
| ≤0.25 | 114 | 0.291 | 0.471 | tenemos, grupo, palabra |
| **≤0.05** | 69 | 0.286 | 0.452 | **suchet, prestige, oslander, gebhardt** |

At df ≤ 0.05 the candidates finally look like a glossary — `oslander`,
`gebhardt`, `napolitano`, `kirchner`, `deakin`, `hobbes`, `optau`, `andina`,
`directiva` — proper names and domain terms, which is what this is for. It
costs 11 points of error-precision to get there, and it is still ~2× SUGD.

## The decisive test, not yet run

None of the above establishes a contribution. What does: **substitute exp26's
predicted glossary for exp23's oracle glossary in the same budget sweep, on the
same sessions.** exp23 measures the ceiling with gold error labels; exp26 is
the deployable version. The fraction of that ceiling exp26 recovers is the
result — and if it recovers little, this is a good detector that does not help
downstream, which is exactly where three previous methods in this repo died.

Pre-registered before running: exp26 must recover a **meaningful and
CI-separated** fraction of the oracle's gain over k=0. Beating the *no-glossary*
baseline is not sufficient; it must be compared against the oracle ceiling.

Blocked on exp23 finishing (GPU).

## Reproducibility

`experiments/exp26_type_failure_detection/detect_types.py` — CPU-only, builds
on `experiments/exp25_graph_error_detection/graph_detect.py`. Word-level scores
are out-of-fold (5-fold, grouped by session) so no session appears in both
train and test; type scores aggregate those out-of-fold predictions.
