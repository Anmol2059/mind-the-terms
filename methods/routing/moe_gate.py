"""Mixture-of-Experts gated routing for glossary injection (exp11, Ch.6).

Experts
-------
Each expert is a different *term-handling strategy*, not a different model:

  LEAVE_ALONE  -- inject nothing; keep the baseline decode for this term.
  PROMPT       -- prompt-bias the term (Whisper `initial_prompt`).
  LOGIT        -- logit-bias the term (SequenceBiasLogitsProcessor).
  VERIFY_FIRST -- run the round-trip consistency check first
                  (`methods/routing/roundtrip.py`), escalate to LOGIT only
                  if the term failed to survive the round trip, otherwise
                  LEAVE_ALONE.

Why LEAVE_ALONE has to be an option
------------------------------------
A fair baseline-vs-injected TermAcc comparison (same discovered glossary
used as the term list for both arms, not the older oracle-list baseline)
found the unmodified baseline sometimes recovers a discovered term
slightly MORE often than the injected system does -- SUGD+LLM+dynamic
scored 0.8444 injected against 0.8563 baseline. Not statistically
significant, but the point estimate is negative, and the mechanism is
clear: SUGD flags a term because temperature-sampled re-decodes disagreed
about it, which does NOT imply the deterministic baseline decode actually
got it wrong. Injecting on every flagged candidate can therefore displace
an answer that was already correct. A router that cannot choose to do
nothing cannot avoid that failure.

Why VERIFY_FIRST has to be an option
--------------------------------------
It covers the complementary failure: a *confidently wrong* transcription,
where Whisper's entropy and sample-disagreement both stay low and SUGD is
structurally blind (see `methods/routing/roundtrip.py`). Round-trip
divergence detects those without any confidence signal at all.

Interpreting-studies grounding
-------------------------------
The premise -- that effort should be allocated selectively rather than
uniformly -- is not invented here. Gile's Effort Models describe
simultaneous interpreting as a finite processing-capacity budget shared
across listening/analysis, memory, production, and coordination efforts,
with failure occurring when total demand exceeds available capacity; the
interpreting literature working in that framework repeatedly identifies
proper names and dense/rare terminology as "problem triggers" that spike
local processing demand. That an independent field, studying human
interpreters rather than models, converges on rare terms and proper names
as the specific high-cost points is a genuine external corroboration of
this thesis's premise -- and it motivates routing effort per term rather
than uniformly. It is offered as motivation, not as evidence for any
result here.

What is and is not trained
---------------------------
**Whisper and NLLB are frozen throughout.** Nothing in the cascade is
fine-tuned, and no base-model weight is updated anywhere in exp11. The
only learned object in this architecture is `MoEGate` below: a
multinomial logistic regression over a handful of cheap per-term
features. The accurate claim is "training-free adaptation of the base
models, with a lightweight learned router trained on already-collected
measurement labels" -- not "training-free" unqualified.

Why a linear model, deliberately
---------------------------------
The label set is small (6 terms x 126 sessions = at most 756 examples) and
expensive to enlarge (each label costs two cascade decodes). A
higher-capacity model would overfit that, and the point of the gate is to
replace an expensive measurement with a cheap prediction, not to be
interesting in itself. Logistic regression is also inspectable -- its
coefficients say which routing feature actually carries signal, which is
reportable in the thesis in a way an MLP's weights are not.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class Expert(str, Enum):
    LEAVE_ALONE = "leave_alone"
    PROMPT = "prompt"
    LOGIT = "logit"
    VERIFY_FIRST = "verify_first"


# The three experts the gate chooses between directly. VERIFY_FIRST is a
# derived policy over LOGIT/LEAVE_ALONE (see `resolve_verify_first`), so it
# is evaluated as a routing *rule*, not as a fourth class the gate predicts.
GATE_CLASSES = [Expert.LEAVE_ALONE, Expert.PROMPT, Expert.LOGIT]

FEATURE_NAMES = [
    "rrf_score",
    "rank",
    "centrality",
    "mutual_reinforcement",
    "graph_degree",
    "transcript_count",
    "roundtrip_divergence",
    "roundtrip_support",
    "sugd_entropy",
    "sugd_disagreement",
    "n_chars",
    "n_words",
    "from_sugd",  # 1.0 if SUGD proposed it (has entropy/disagreement), else 0.0
]

TIE_EPSILON = 1e-4
"""Deltas smaller than this in magnitude count as no measurable effect.

Not arbitrary: exp04's tau/beta calibration found genuine whole-session
COMET-Kiwi instability (3 of 26 probe sessions had every candidate term
tied to the identical delta, because the session-level score swung when
ANY term was injected). Treating sub-epsilon differences as real would
train the gate on decoding noise. On a tie, LEAVE_ALONE wins -- the
conservative choice, since it is the only expert that cannot displace an
already-correct baseline answer.
"""


def features_from_record(rec: dict) -> np.ndarray:
    """Build one feature row from a Stage A per-term record.

    Missing SUGD signals (a term that came from LLM-proposal, not SUGD)
    become 0.0 with the `from_sugd` indicator off, so the model can learn a
    different intercept for those rather than treating a missing
    uncertainty score as a confident zero.
    """
    ent = rec.get("sugd_entropy")
    dis = rec.get("sugd_disagreement")
    from_sugd = 1.0 if ent is not None else 0.0
    return np.array([
        float(rec.get("rrf_score") or 0.0),
        float(rec.get("rank") or 0),
        float(rec.get("centrality") or 0.0),
        float(rec.get("mutual_reinforcement") or 0.0),
        float(rec.get("graph_degree") or 0.0),
        float(rec.get("transcript_count") or 0),
        float(rec.get("roundtrip_divergence") or 0.0),
        float(rec.get("roundtrip_support") or 0),
        float(ent or 0.0),
        float(dis or 0.0),
        float(rec.get("n_chars") or 0),
        float(rec.get("n_words") or 0),
        from_sugd,
    ], dtype=np.float64)


def expert_deltas(rec: dict) -> dict[Expert, float]:
    return {
        Expert.LEAVE_ALONE: 0.0,
        Expert.PROMPT: float(rec["delta_prompt"]),
        Expert.LOGIT: float(rec["delta_logit"]),
    }


def best_expert(rec: dict, tie_epsilon: float = TIE_EPSILON) -> Expert:
    """The expert that actually produced the best measured outcome.

    Ties within `tie_epsilon` resolve to LEAVE_ALONE (see TIE_EPSILON).
    """
    d = expert_deltas(rec)
    best = max(d.values())
    if best <= tie_epsilon:
        return Expert.LEAVE_ALONE
    for e in (Expert.PROMPT, Expert.LOGIT):
        if abs(d[e] - best) <= tie_epsilon:
            return e
    return Expert.LEAVE_ALONE


def resolve_verify_first(rec: dict, divergence_threshold: float = 0.5) -> Expert:
    """VERIFY_FIRST as a concrete rule: escalate to LOGIT only on a failed round trip.

    Requires `roundtrip_support > 0` as well -- a term the speaker never
    actually said has nothing to verify, and escalating on it would inject
    forcefully on a hallucinated candidate.
    """
    if int(rec.get("roundtrip_support") or 0) > 0 and \
       float(rec.get("roundtrip_divergence") or 0.0) >= divergence_threshold:
        return Expert.LOGIT
    return Expert.LEAVE_ALONE


@dataclass
class RegressionGate:
    """Router that predicts each expert's delta, then picks the argmax.

    Why this exists alongside the classifier
    -----------------------------------------
    `train_gate`'s classifier is trained on `best_expert`, i.e. the argmax
    of three measured deltas. That label throws away magnitude: a term
    where prompt beats logit by 0.0001 and one where it beats it by 0.05
    produce the identical training signal, even though only the second is
    worth acting on. When the measurements are noisy -- and exp04 already
    documented whole-session COMET-Kiwi swings large enough to tie every
    term in a session -- the argmax label is dominated by noise, because
    the ordering of three near-identical numbers flips on nothing.

    This variant instead fits one ridge regression per expert onto that
    expert's measured delta, and routes to whichever expert has the highest
    *predicted* delta. It uses the magnitude of every example rather than
    only its ranking, so near-ties contribute almost nothing to the fit
    instead of contributing a full training label, and it optimizes the
    quantity actually reported (realized delta) rather than a proxy
    (routing accuracy). Ridge regularization is deliberate given how few
    labels exist and how expensive each one is.

    Both routers are trained and reported; whichever is better on held-out
    realized delta is the one Stage C deploys, and the comparison itself is
    reported rather than quietly resolved.
    """

    models: dict           # Expert -> fitted sklearn Pipeline
    feature_names: list[str]

    def predict(self, feats: np.ndarray) -> list[Expert]:
        experts = list(self.models.keys())
        preds = np.stack([self.models[e].predict(feats) for e in experts], axis=1)
        # LEAVE_ALONE is exactly 0.0 by construction, never predicted.
        cols = list(experts)
        preds = np.concatenate([preds, np.zeros((preds.shape[0], 1))], axis=1)
        cols = cols + [Expert.LEAVE_ALONE]
        idx = preds.argmax(axis=1)
        return [cols[int(i)] for i in idx]

    def coefficients(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for e, pipe in self.models.items():
            coef = pipe.named_steps["reg"].coef_
            out[e.value] = {n: float(c) for n, c in zip(self.feature_names, np.ravel(coef))}
        return out


def train_regression_gate(feats: np.ndarray, records: list[dict], alpha: float = 10.0) -> RegressionGate:
    """Fit one ridge regressor per non-trivial expert onto its measured delta."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    models = {}
    for expert, key in ((Expert.PROMPT, "delta_prompt"), (Expert.LOGIT, "delta_logit")):
        y = np.array([float(r[key]) for r in records])
        pipe = Pipeline([("scale", StandardScaler()), ("reg", Ridge(alpha=alpha))])
        pipe.fit(feats, y)
        models[expert] = pipe
    return RegressionGate(models=models, feature_names=list(FEATURE_NAMES))


@dataclass
class MoEGate:
    """Multinomial logistic-regression router over the three direct experts."""

    model: object                     # sklearn Pipeline
    classes: list[Expert]
    feature_names: list[str]

    def predict(self, feats: np.ndarray) -> list[Expert]:
        idx = self.model.predict(feats)
        return [self.classes[int(i)] for i in idx]

    def predict_proba(self, feats: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(feats)

    def coefficients(self) -> dict[str, dict[str, float]]:
        """Per-class feature coefficients, on the standardized feature scale.

        Handles sklearn's binary special case correctly: with two classes,
        `coef_` has a SINGLE row, and that row belongs to the *positive*
        class (`classes_[1]`), not to the first class. Naively zipping rows
        against `self.classes` therefore attaches the coefficients to the
        wrong expert and reports every sign backwards -- caught by a
        synthetic test where the planted rule was known, and fixed here.
        The negative class's coefficients are the negation of that row.
        """
        clf = self.model.named_steps["clf"]
        coef = np.atleast_2d(clf.coef_)
        out: dict[str, dict[str, float]] = {}
        if coef.shape[0] == 1 and len(self.classes) == 2:
            row = coef[0]
            out[self.classes[1].value] = {n: float(c) for n, c in zip(self.feature_names, row)}
            out[self.classes[0].value] = {n: float(-c) for n, c in zip(self.feature_names, row)}
            return out
        for ci, cls in enumerate(self.classes):
            if ci < coef.shape[0]:
                out[cls.value] = {n: float(c) for n, c in zip(self.feature_names, coef[ci])}
        return out


def train_gate(feats: np.ndarray, labels: list[Expert], seed: int = 42,
               C: float = 1.0) -> MoEGate:
    """Fit the router. Small, regularized, standardized, class-balanced.

    `class_weight="balanced"` matters here: the label distribution is
    expected to be dominated by LEAVE_ALONE (most terms measurably help
    neither way), and an unbalanced fit would collapse to predicting the
    majority class, which is a degenerate router even if its accuracy looks
    respectable.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    present = [c for c in GATE_CLASSES if c in set(labels)]
    index = {c: i for i, c in enumerate(present)}
    y = np.array([index[l] for l in labels])

    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, C=C, class_weight="balanced",
                                   random_state=seed)),
    ])
    pipe.fit(feats, y)
    return MoEGate(model=pipe, classes=present, feature_names=list(FEATURE_NAMES))
