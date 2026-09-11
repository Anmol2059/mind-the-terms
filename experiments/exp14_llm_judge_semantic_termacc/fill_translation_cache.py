"""Warm the persistent es->en term cache. The only GPU step of the exp14 fix.

Translates every glossary candidate this repo scores, once, and persists it to
`data/cache/term_translations_es_en.json`. After this runs, `rescore_grounded.py`
-- and any future grounded re-score -- is CPU-only.

Defaults to the two conditions exp14 judged; `--all` covers every discovered
glossary so no later re-score has to touch a GPU again. Resumable: interrupt it
and re-run, it picks up from the cache.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.common import term_translation_cache as ttc  # noqa: E402

DEFAULT_DIRS = ["fused_sugd_llm", "fused_sugd_gemini"]


def terms_in(gdirs: list[str]) -> list[str]:
    out = []
    for g in gdirs:
        for f in sorted((REPO_ROOT / "data/glossaries/discovered" / g).glob("*.json")):
            for c in json.loads(f.read_text())["candidates"]:
                t = c.get("term") or c.get("word")
                if t:
                    out.append(t)
    return out


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--all", action="store_true",
                    help="every glossary under data/glossaries/discovered, not just exp14's two")
    ap.add_argument("--dirs", nargs="*", default=None)
    args = ap.parse_args()

    root = REPO_ROOT / "data/glossaries/discovered"
    gdirs = args.dirs or ([d.name for d in sorted(root.iterdir()) if d.is_dir()]
                          if args.all else DEFAULT_DIRS)
    print(f"glossaries: {', '.join(gdirs)}")
    ttc.fill(terms_in(gdirs), device=args.device)
    print(f"cache now holds {len(ttc.load())} terms at {ttc.CACHE_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
