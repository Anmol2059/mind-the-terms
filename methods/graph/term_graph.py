"""Graph-structured term importance (thesis Ch.6, Graph-MoE architecture).

Builds a per-session graph over discovered candidate terms and scores each
term's importance by graph centrality. Nodes are terms; edges combine two
independent, *continuous* relatedness signals:

  1. **Semantic similarity** -- cosine between frozen-NLLB term embeddings
     (`methods/embeddings/nllb_term_embeddings.py`).
  2. **Discourse co-occurrence** -- how often two terms appear near each
     other in this session's own ASR transcript.

Why continuous edges, and what this is fixing
----------------------------------------------
This is a direct, deliberate response to exp07's diagnosed failure
(`results/tables/exp07_retrieval_memory.md`). RAGM pooled glossary terms
across sessions using a **categorical** relevance rule -- "same EPIC
parliamentary event, therefore relevant" -- and it did not merely fail to
help: it produced the lowest COMET-Kiwi of any dynamic-policy condition in
the thesis, the only statistically significant quality cost (p=0.019), and
a *wider* singleton/recurring cold-start gap (7.35 pts) than either
same-session condition (5.33 / 5.51 pts). exp07's own stated first
explanation was that event membership is a coarse proxy: a term from
another session on the same debate is not guaranteed to be one this
speaker actually needs.

The fix here is to never make a binary membership decision at all. Every
term stays in one session's own graph, and its importance is a continuous
quantity derived from measured similarity and measured co-occurrence, so a
weakly-connected incidental term is *down-weighted* rather than admitted
or rejected wholesale. Whether this actually avoids repeating exp07's
failure is an empirical question exp11 answers, not an assumption.

Two centrality mechanisms, both cited and both training-free
-------------------------------------------------------------
`textrank_centrality` is the PageRank-style computation of Mihalcea &
Tarau (2004), "TextRank: Bringing Order into Texts" (EMNLP 2004), applied
to a weighted undirected term graph -- the standard unsupervised keyword-
importance method, no training, no labels.

`mutual_reinforcement` implements the bipartite propagation of Zha (2002),
"Generic Summarization and Keyphrase Extraction Using Mutual Reinforcement
Principle and Sentence Clustering" (SIGIR 2002, pp. 113-120): terms and
sentences reinforce each other's saliency across a bipartite term-sentence
graph, so an important term is one occurring in important sentences and an
important sentence is one containing important terms. It is offered as a
complementary alternative to plain centrality, not a replacement, and
exp11 reports both rather than picking one on intuition.

Both citations were verified directly against the papers' own records
before being written here, per this thesis's citation convention.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np

_WORD = re.compile(r"\w+", re.UNICODE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _norm(s: str) -> str:
    """Casefold + strip accents, so 'Adhesión' and 'adhesion' match as tokens."""
    s = unicodedata.normalize("NFD", s.casefold())
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def _tokens(text: str) -> list[str]:
    return [_norm(m.group()) for m in _WORD.finditer(text)]


@dataclass
class TermGraph:
    terms: list[str]
    adjacency: np.ndarray            # [n, n] symmetric, non-negative, zero diagonal
    sim: np.ndarray                  # semantic component, for inspection
    cooc: np.ndarray                 # discourse component, for inspection
    counts: list[int] = field(default_factory=list)  # occurrences in transcript


def term_occurrences(term: str, tokens: list[str]) -> list[int]:
    """Token positions where `term` occurs (multi-word terms match as a span)."""
    parts = _tokens(term)
    if not parts:
        return []
    if len(parts) == 1:
        return [i for i, t in enumerate(tokens) if t == parts[0]]
    n = len(parts)
    return [i for i in range(len(tokens) - n + 1) if tokens[i:i + n] == parts]


def term_sentence_matrix(terms: list[str], transcript: str) -> tuple[np.ndarray, list[str]]:
    """[n_terms, n_sentences] occurrence-count matrix, plus the sentences.

    Shared by both the co-occurrence edges in `build_term_graph` and the
    bipartite propagation in `mutual_reinforcement`, so the two mechanisms
    are computed over exactly the same discourse structure rather than two
    subtly different notions of "appears near".
    """
    sentences = [x.strip() for x in _SENTENCE_SPLIT.split(transcript.strip()) if x.strip()]
    n, m = len(terms), len(sentences)
    A = np.zeros((n, m), dtype=np.float64)
    for j, sent in enumerate(sentences):
        toks = _tokens(sent)
        for i, t in enumerate(terms):
            A[i, j] = float(len(term_occurrences(t, toks)))
    return A, sentences


def build_term_graph(
    terms: list[str],
    embeddings: np.ndarray,
    transcript: str,
    sim_threshold: float = 0.5,
    alpha: float = 0.5,
) -> TermGraph:
    """Build the per-session term graph.

    Args:
        terms: candidate terms, this session's glossary.
        embeddings: L2-normalized [n, d] from `embed_terms(terms)`, same order.
        transcript: this session's baseline (un-injected) ASR transcript --
            deliberately the baseline one, so the graph is computed from
            evidence available *before* any injection decision is made and
            cannot leak information from the system's own biased output.
        sim_threshold: cosine below this contributes no semantic edge. Keeps
            the graph from degenerating into a near-complete graph where
            centrality is uninformative (every node connected to every other
            at a low weight ranks everything equally).
        alpha: weight on the semantic component; (1-alpha) on co-occurrence.

    Co-occurrence is **sentence-bounded**: two terms co-occur as often as
    they appear in the same sentence. This replaced an earlier flat
    30-token sliding window, which unit-testing showed degenerates on short
    transcripts -- with a window wider than the whole transcript, every term
    co-occurs with every other, the discourse component becomes a constant,
    and centrality collapses to ties. Sentence bounding removes the
    arbitrary window hyperparameter entirely and ties the discourse signal
    to the same term-sentence structure Zha (2002) propagates over.
    """
    n = len(terms)
    if n == 0:
        z = np.zeros((0, 0), dtype=np.float32)
        return TermGraph(terms=[], adjacency=z, sim=z, cooc=z, counts=[])

    from methods.embeddings.nllb_term_embeddings import cosine_matrix

    sim = cosine_matrix(embeddings) if embeddings.shape[0] == n else np.zeros((n, n), np.float32)
    sim = np.where(sim >= sim_threshold, sim, 0.0).astype(np.float32)

    A, _ = term_sentence_matrix(terms, transcript)
    present = (A > 0).astype(np.float64)
    cooc = (present @ present.T).astype(np.float32)
    np.fill_diagonal(cooc, 0.0)
    if cooc.max() > 0:
        cooc /= cooc.max()

    adjacency = (alpha * sim + (1.0 - alpha) * cooc).astype(np.float32)
    np.fill_diagonal(adjacency, 0.0)
    return TermGraph(terms=list(terms), adjacency=adjacency, sim=sim, cooc=cooc,
                     counts=[int(A[i].sum()) for i in range(n)])


def textrank_centrality(
    adjacency: np.ndarray, damping: float = 0.85, max_iter: int = 100, tol: float = 1e-6,
) -> np.ndarray:
    """Weighted PageRank / TextRank scores, summing to 1.

    Isolated nodes (no edges at all) are a real case here -- a term with no
    similar neighbour and no co-occurring neighbour -- and they correctly
    receive only the uniform teleport mass, i.e. the floor score. That is
    the intended behaviour: an incidental, unconnected term should rank low.
    """
    n = adjacency.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    if n == 1:
        return np.ones(1, dtype=np.float32)

    out = adjacency.sum(axis=1)
    dangling = out == 0
    safe_out = np.where(dangling, 1.0, out)
    transition = (adjacency / safe_out[:, None]).T  # column-stochastic over non-dangling

    scores = np.full(n, 1.0 / n, dtype=np.float64)
    teleport = (1.0 - damping) / n
    for _ in range(max_iter):
        dangling_mass = damping * scores[dangling].sum() / n
        new = teleport + dangling_mass + damping * (transition @ scores)
        new /= new.sum()
        if np.abs(new - scores).sum() < tol:
            scores = new
            break
        scores = new
    return scores.astype(np.float32)


def mutual_reinforcement(
    terms: list[str], transcript: str, max_iter: int = 100, tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Zha (2002) mutual-reinforcement saliency on a term-sentence bipartite graph.

    Returns (term_saliency, sentence_saliency), each L1-normalized.

    The iteration is the standard power method on the bipartite adjacency A
    (terms x sentences): u <- A v / ||A v||, v <- A^T u / ||A^T u||, which
    converges to the dominant singular vector pair -- exactly the mutual-
    reinforcement fixed point Zha describes ("a term is salient if it occurs
    in salient sentences; a sentence is salient if it contains salient
    terms"). Zha's full method additionally clusters sentences into topical
    groups first and applies this within each cluster; that clustering step
    is NOT reproduced here, because EPIC sessions are single-topic
    parliamentary interventions (one speaker, one agenda item), so the
    within-cluster case is the whole session. Stated explicitly rather than
    implying a full reimplementation.
    """
    A, sentences = term_sentence_matrix(terms, transcript)
    n, m = len(terms), len(sentences)
    if n == 0 or m == 0:
        return np.zeros(n, dtype=np.float32), np.zeros(m, dtype=np.float32)

    if A.sum() == 0:
        return (np.full(n, 1.0 / n, dtype=np.float32), np.full(m, 1.0 / m, dtype=np.float32))

    u = np.full(n, 1.0 / np.sqrt(n))
    v = np.full(m, 1.0 / np.sqrt(m))
    for _ in range(max_iter):
        u_new = A @ v
        nu = np.linalg.norm(u_new)
        u_new = u_new / nu if nu > 0 else u
        v_new = A.T @ u_new
        nv = np.linalg.norm(v_new)
        v_new = v_new / nv if nv > 0 else v
        if np.abs(u_new - u).sum() + np.abs(v_new - v).sum() < tol:
            u, v = u_new, v_new
            break
        u, v = u_new, v_new

    u = np.abs(u); v = np.abs(v)
    u = u / u.sum() if u.sum() > 0 else np.full(n, 1.0 / n)
    v = v / v.sum() if v.sum() > 0 else np.full(m, 1.0 / m)
    return u.astype(np.float32), v.astype(np.float32)
