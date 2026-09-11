"""Turn exp26's out-of-fold type ranking into a real glossary directory.

Writes data/glossaries/discovered/exp26_<model>/<session>.json in the exact
format oracle glossaries use, so exp23's existing run.py sweep can be pointed
at it unchanged, with no new injection code. This is the step that was
missing: without a real glossary on disk there is no way to re-decode with
exp26's own picks, and the previous attempt at comparing exp26 to the oracle
tried to shortcut that by reusing the oracle's already-decoded output, which
cannot work because exp23 never saved the decoded text, only hit and total
counts.

The one thing this script is careful about, because this repo has been bitten
by it twice before (exp20, exp23): the candidate written to the glossary file
is the ORIGINAL surface form as it appears in the ASR's own decode, accents
and case intact and trailing punctuation stripped, never the normalized token
used internally for ranking. Matching and ranking happen on the normalized
type; the most frequent original surface form for that type in the session is
what gets stored.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict, Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments/exp25_graph_error_detection"))

import numpy as np  # noqa: E402
from graph_detect import (  # noqa: E402
    MODELS, SIGNALS, EXP18, _norm, is_label_noise, graph_features, cv_auc,
)

MODEL_TO_DISPLAY = {"openai/whisper-small": "whisper-small",
                    "openai/whisper-large-v3": "whisper-large-v3"}


def load_sessions_with_surface(glob: str):
    """Like graph_detect.load_sessions, but also keeps the original surface
    form of each kept word, in lockstep with the same filtering so indices
    line up exactly with s["types"]."""
    paths = sorted(EXP18.glob(glob))
    paths = [p for p in paths if "whisper" not in p.name or "whisper" in glob]
    out, seen = [], set()
    for p in paths:
        raw = json.loads(p.read_text())
        for r in (raw["records"] if isinstance(raw, dict) else raw):
            if r["source_text_id"] in seen:
                continue
            seen.add(r["source_text_id"])
            keep = [w for w in r["words"]
                    if not is_label_noise(w["word"]) and all(s in w for s in SIGNALS)]
            if len(keep) < 5:
                continue
            out.append({
                "sid": r["source_text_id"],
                "X": np.array([[float(w[s]) for s in SIGNALS] for w in keep]),
                "y": np.array([0 if w["correct"] else 1 for w in keep]),
                "types": [_norm(w["word"]) for w in keep],
                "surface": [re.sub(r'[.,;:!?¿¡"\'()]+$', "", w["word"]) for w in keep],
            })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(MODEL_TO_DISPLAY))
    ap.add_argument("--top-k", type=int, default=25,
                    help="max candidates per session; exp23 slices this per budget")
    args = ap.parse_args()

    disp = MODEL_TO_DISPLAY[args.model]
    glob = dict((n, g) for n, _, g in MODELS)[disp]

    sessions = load_sessions_with_surface(glob)
    print(f"{len(sessions)} sessions loaded for {args.model}")
    if len(sessions) < 100:
        print("Too few sessions -- is exp18's extraction for this model complete?")
        return 1

    y = np.concatenate([s["y"] for s in sessions])
    g = np.concatenate([np.full(len(s["y"]), s["sid"]) for s in sessions])
    X = np.hstack([np.vstack([s["X"] for s in sessions]),
                   np.vstack([graph_features(s) for s in sessions])])
    rng = np.random.default_rng(0)
    _, _, _, oof = cv_auc(X, y, g, rng, 0, 1)

    out_dir = REPO_ROOT / f"data/glossaries/discovered/exp26_{disp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    pos, n_written = 0, 0
    for s in sessions:
        n = len(s["y"])
        o = oof[pos:pos + n]
        pos += n

        by_type_idx = defaultdict(list)
        for i, t in enumerate(s["types"]):
            by_type_idx[t].append(i)

        types = sorted(by_type_idx, key=lambda t: -o[by_type_idx[t]].max())[: args.top_k]
        candidates = []
        for t in types:
            surf_counts = Counter(s["surface"][i] for i in by_type_idx[t])
            term = surf_counts.most_common(1)[0][0]
            candidates.append({"term": term, "score": float(o[by_type_idx[t]].max())})

        payload = {"source_text_id": s["sid"], "candidates": candidates}
        (out_dir / f"{s['sid']}.json").write_text(
            json.dumps(payload, indent=1, ensure_ascii=False))
        n_written += 1

    print(f"Written {n_written} glossary files to {out_dir}")
    print("Next: run exp23's sweep against this glossary, e.g.")
    print(f"  venv/bin/python experiments/exp23_weak_asr_headroom/run.py "
          f"--model {args.model} --glossary exp26_{disp} --device cuda:0 --shard 0 --num-shards 2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
