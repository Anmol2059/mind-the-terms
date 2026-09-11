"""Frozen-NLLB term embeddings (thesis Ch.6, Graph-MoE routing architecture).

Gets a dense vector for each discovered candidate term by mean-pooling the
**already-loaded, completely frozen** NLLB-200-3.3B encoder's final hidden
states. No fine-tuning, no new model, no extra download: NLLB is resident
throughout this pipeline anyway as the cascade's MT stage
(`methods/cascade/nllb_mt.py`), so term vectors are effectively free.

Why this is a sound thing to do, with a real citation
-----------------------------------------------------
Espana-Bonet et al. (2017), "An Empirical Analysis of NMT-Derived
Interlingual Embeddings and their Use in Parallel Sentence Identification"
(arXiv:1704.05415), studied exactly this object -- the output of a trained
NMT encoder, used directly as a semantic representation without any
task-specific training -- and measured cosine similarity across
translations, semantically related pairs, and unrelated pairs. They found
the encoder's context vectors work well enough as an interlingua that
parallel-sentence identification from those vectors alone reaches F1=98.2%.
That is the property this module relies on: cosine distance in NLLB
encoder space is a usable proxy for semantic relatedness, with the encoder
left frozen. Verified against the paper's own abstract before citing, per
this thesis's citation-verification convention.

The claim is scoped deliberately. Espana-Bonet et al. studied *sentence*
representations from an RNN-based NMT encoder; this module applies the same
extraction to short *term* strings on a Transformer encoder. Neither the
unit (term vs. sentence) nor the architecture is identical, so this is a
reasonable extension of a verified result, not a direct instance of it --
which is why `sanity_check()` below exists and why exp11's write-up reports
its output rather than assuming the property holds here.

Caching
-------
Term vectors are deterministic given the frozen encoder, so they are cached
on disk per term string. A full 126-session run touches only a few thousand
distinct terms, so the cache converges almost immediately.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "data" / "embeddings" / "nllb_terms"

SRC_LANG = "spa_Latn"


@lru_cache(maxsize=1)
def _encoder(device: str = "cuda"):
    """Reuse the cascade's own NLLB load (lru_cache'd there, maxsize=1).

    Deliberately goes through `methods.cascade.nllb_mt._load_model` rather
    than loading a second copy: that function is `lru_cache`d, so if the
    calling process has already translated anything, this is free and adds
    zero GPU memory. The tokenizer it returns is configured src_lang=spa_Latn,
    which is what we want for Spanish candidate terms.
    """
    from methods.cascade.nllb_mt import _load_model

    tokenizer, model = _load_model(device=device)
    return tokenizer, model.get_encoder(), model


def _cache_path(term: str) -> Path:
    h = hashlib.sha1(term.encode("utf-8")).hexdigest()[:16]
    return CACHE_DIR / f"{h}.npy"


def embed_terms(terms: list[str], device: str = "cuda", use_cache: bool = True) -> np.ndarray:
    """Return an L2-normalized [n_terms, d] float32 matrix of term vectors.

    Mean-pools the frozen encoder's last hidden state over real (non-pad,
    non-special) token positions. L2 normalization means a plain dot product
    between two rows is their cosine similarity.
    """
    import torch

    if not terms:
        return np.zeros((0, 1024), dtype=np.float32)

    out: list[np.ndarray | None] = [None] * len(terms)
    todo: list[int] = []
    for i, t in enumerate(terms):
        p = _cache_path(t)
        if use_cache and p.exists():
            try:
                out[i] = np.load(p)
                continue
            except (ValueError, OSError):
                pass  # corrupt/partial cache entry -> just recompute
        todo.append(i)

    if todo:
        tokenizer, encoder, _ = _encoder(device=device)
        batch = [terms[i] for i in todo]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=32)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            hidden = encoder(**enc).last_hidden_state  # [b, seq, d]
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        pooled = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
        vecs = pooled.cpu().numpy().astype(np.float32)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        for j, i in enumerate(todo):
            out[i] = vecs[j]
            if use_cache:
                np.save(_cache_path(terms[i]), vecs[j])

    return np.stack([v for v in out if v is not None])


def cosine_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity of already-L2-normalized rows, diagonal zeroed."""
    if embeddings.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float32)
    sim = embeddings @ embeddings.T
    np.fill_diagonal(sim, 0.0)
    return np.clip(sim, -1.0, 1.0).astype(np.float32)


def sanity_check(device: str = "cuda") -> dict:
    """Does cosine distance in this space actually track relatedness for TERMS?

    Espana-Bonet et al.'s verified result is about sentences on an RNN
    encoder; this module uses short terms on a Transformer encoder, so the
    property is assumed, not inherited. This check tests the assumption
    directly on real EPIC vocabulary, using three groups whose expected
    ordering is unambiguous:

      related   -- parliamentary near-synonyms / morphological variants
      unrelated -- domain-foreign concrete nouns
      translation -- ES/EN pairs of the same concept

    Passes if mean(related) and mean(translation) both clearly exceed
    mean(unrelated). Reported honestly in exp11's write-up either way.
    """
    related = [("adhesión", "adhesion"), ("parlamento", "cámara"),
               ("comisión", "comisario"), ("presidente", "presidencia"),
               ("enmienda", "enmiendas")]
    unrelated = [("adhesión", "bicicleta"), ("parlamento", "zanahoria"),
                 ("comisión", "guitarra"), ("presidente", "tomate"),
                 ("enmienda", "ballena")]
    translation = [("turquía", "turkey"), ("comisión", "commission"),
                   ("presidente", "president"), ("acuerdo", "agreement"),
                   ("derechos", "rights")]

    def mean_sim(pairs):
        vals = []
        for a, b in pairs:
            e = embed_terms([a, b], device=device)
            vals.append(float(e[0] @ e[1]))
        return float(np.mean(vals)), [round(v, 4) for v in vals]

    r_mean, r_vals = mean_sim(related)
    u_mean, u_vals = mean_sim(unrelated)
    t_mean, t_vals = mean_sim(translation)
    return {
        "related_mean": r_mean, "related_vals": r_vals,
        "unrelated_mean": u_mean, "unrelated_vals": u_vals,
        "translation_mean": t_mean, "translation_vals": t_vals,
        "passes": bool(r_mean > u_mean and t_mean > u_mean),
        "related_margin": r_mean - u_mean,
        "translation_margin": t_mean - u_mean,
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Sanity-check frozen-NLLB term embeddings.")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    print(json.dumps(sanity_check(device=a.device), indent=2, ensure_ascii=False))
