"""LaBSE-based cross-lingual semantic similarity (Feng et al. 2022,
arXiv:2007.01852), loaded via plain `transformers` -- NOT the
`sentence-transformers` package, which pulls a transformers/huggingface-hub
version incompatible with unbabel-comet already pinned in this repo's venv
(confirmed by breaking COMET-Kiwi at runtime, not just at import, when
tried). LaBSE's own model card documents this exact mean-pool + L2-normalize
recipe as equivalent to loading it through sentence-transformers.

Used as Luis's suggested "official metric for multilingual embeddings":
cosine similarity between the Spanish source (or English reference) and
the system's English output, independent of exact-string term matching,
as a semantic-similarity complement to TermAcc.
"""

from __future__ import annotations

from functools import lru_cache

MODEL_NAME = "sentence-transformers/LaBSE"


@lru_cache(maxsize=1)
def _load(device: str = "cpu"):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()
    return tokenizer, model


def embed(texts: list[str], device: str = "cpu", batch_size: int = 32):
    """L2-normalized LaBSE sentence embeddings, [n, 768]."""
    import torch

    tokenizer, model = _load(device=device)
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            emb = model(**enc).pooler_output  # LaBSE's pooler IS the intended sentence embedding
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            out.append(emb.cpu())
    return torch.cat(out, dim=0)


def cosine_similarity(texts_a: list[str], texts_b: list[str], device: str = "cpu") -> list[float]:
    """Pairwise cosine similarity, texts_a[i] vs texts_b[i]. Embeddings are
    already L2-normalized, so cosine similarity is just the dot product."""
    assert len(texts_a) == len(texts_b)
    ea, eb = embed(texts_a, device=device), embed(texts_b, device=device)
    return (ea * eb).sum(dim=1).tolist()
