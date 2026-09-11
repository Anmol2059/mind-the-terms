"""Adapter: reformat exp01's large-v3 baseline ASR transcripts into the same
checkpoint shape exp29's run.py expects (source_text_id -> {baseline, logit}
each carrying an 'asr' field), so exp29 can run unmodified on large-v3.

Only the 'baseline' arm is real here -- large-v3's plain, unbiased ASR
output. The 'logit' arm is a placeholder duplicate (large-v3's own
ASR-side logit-biased transcript is not cached anywhere in this run), so
this only powers the asr0_mt0 / asr0_mt1 comparison (does MT-side bias
help on top of PLAIN ASR), which is the single highest-value, cheapest
question right now: does the effect exp29 found on small/base generalize
to the model the whole thesis is built around. The asr1_* rows in exp29's
output should be read as "not meaningful for large-v3" until a real
ASR-side logit decode is added.
"""
import json
from pathlib import Path

REPO = Path("/mnt/thau08a/aguragain/TFM")
SRC = REPO / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl"
OUT = REPO / "experiments/exp04_injection_ablation/results/.checkpoint_inject_whisper-large-v3_fused_sugd_llm.json"

records = []
for line in SRC.open():
    if not line.strip():
        continue
    d = json.loads(line)
    asr = d["asr_transcript"]
    records.append({
        "source_text_id": d["source_text_id"],
        "n_terms": None, "n_grounded": None,
        "baseline": {"asr": asr, "mt": None, "hits": 0, "total": 0},
        "logit": {"asr": asr, "mt": None, "hits": 0, "total": 0},  # placeholder, see docstring
        "prompt": {"asr": asr, "mt": None, "hits": 0, "total": 0},
    })

OUT.write_text(json.dumps(records))
print(f"wrote {len(records)} records -> {OUT}")
