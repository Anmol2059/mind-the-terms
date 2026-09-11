"""Translate exp28's independent oracle glossary terms es->en with NLLB.

Extends the shared cache (data/cache/term_translations_es_en.json) in place,
so this only ever has to run for terms not already translated by an earlier
experiment. GPU, but small: a few hundred single-word calls.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from methods.cascade.nllb_mt import translate  # noqa: E402

sys.path.insert(0, str(REPO / "experiments/exp28_fair_comparison"))
from run import build_independent_oracle, load_baseline  # noqa: E402

CACHE_F = REPO / "data/cache/term_translations_es_en.json"


def main(device="cuda:0"):
    cache = json.loads(CACHE_F.read_text())
    sessions = load_baseline()
    oracle = build_independent_oracle(sessions)
    todo = sorted({t for v in oracle.values() for t in v if t not in cache})
    print(f"{len(todo)} oracle terms need translation (cache has {len(cache)})")
    for i, t in enumerate(todo, 1):
        try:
            cache[t] = translate(t, device=device)
        except Exception as e:  # keep partial progress on any failure
            print(f"  ! {t}: {e}")
            continue
        if i % 50 == 0 or i == len(todo):
            CACHE_F.write_text(json.dumps(cache, ensure_ascii=False, indent=0))
            print(f"  {i}/{len(todo)} translated, cache saved")
    CACHE_F.write_text(json.dumps(cache, ensure_ascii=False, indent=0))
    print(f"done; cache now {len(cache)} terms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "cuda:0"))
