"""Persistent es->en cache for glossary candidate terms.

Why this exists
---------------
Every re-scoring pass in this repo (exp14, exp15, exp22, and any future
grounded re-score) needs the same thing: the English form of each Spanish
glossary candidate, because TermAcc is scored against an English reference.
`methods.cascade.nllb_mt.translate` gives that, but it loads NLLB-200-3.3B
and needs a GPU, so every pass has silently re-translated the same few
thousand short strings and none of them persisted the result. exp22 threw
away ~3k translations that exp14's correction then needed again.

This module stores them once, on disk, keyed by the exact surface string
handed to `translate()`. Analysis scripts can then run **CPU-only** as long
as the cache is warm; filling the cache is the only step that needs a GPU,
and it is resumable.

The cache key is the raw term as it appears in the glossary JSON, and the
value is post-processed exactly as exp22 did (`.strip().rstrip(".").lower()`)
so cached values are drop-in identical to what the scorers already used.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_PATH = REPO_ROOT / "data/cache/term_translations_es_en.json"


def load() -> dict[str, str]:
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text())
    return {}


def save(cache: dict[str, str]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CACHE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cache, indent=0, ensure_ascii=False, sort_keys=True))
    tmp.replace(CACHE_PATH)


def missing(terms, cache: dict[str, str] | None = None) -> list[str]:
    """Terms not yet in the cache, deduplicated, order-stable."""
    cache = load() if cache is None else cache
    seen, out = set(), []
    for t in terms:
        if t not in cache and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def fill(terms, device: str = "cuda", save_every: int = 50, verbose: bool = True) -> dict[str, str]:
    """Translate every uncached term and persist. Needs a GPU; resumable.

    Checkpoints every `save_every` terms so an interrupted fill loses at
    most that many translations rather than the whole pass.
    """
    from methods.cascade.nllb_mt import translate

    cache = load()
    todo = missing(terms, cache)
    if verbose:
        print(f"cache: {len(cache)} known, {len(todo)} to translate")
    for i, t in enumerate(todo, 1):
        cache[t] = translate(t, device=device).strip().rstrip(".").lower()
        if i % save_every == 0:
            save(cache)
            if verbose:
                print(f"  {i}/{len(todo)}", flush=True)
    save(cache)
    return cache
