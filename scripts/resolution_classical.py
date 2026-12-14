"""Upgrade 1 for the CLASSICAL methods: work on a bigger image (1536 or 2048 px wide
instead of 1024). Same idea as a bigger input size for YOLO: small eggs get more pixels.
Blurs and filter sizes grow with the image (see pipeline.scaled), so each step keeps its meaning.

  A  : best tuned setting, score threshold re-chosen on validation
  C2 : scorer retrained on train at that size, threshold re-chosen on validation
Run:  python scripts/resolution_classical.py A 1536     (or C2 2048, ...)  -> results/resolution_val.json
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.run_classical import load_split  # noqa: E402
from src.metrics import evaluate  # noqa: E402

OUT = ROOT / "results/resolution_val.json"


def run_A(width):
    from scripts.evaluate import params_A
    from src import baseline_watershed
    p = dict(params_A(), work_width=width)
    per = [([(d["box"], d["score"]) for d in baseline_watershed.run(cv2.imread(str(f)), p)], g)
           for f, g in load_split("val")]
    thr, r = max(((float(round(t, 2)), evaluate(per, score_min=t)) for t in np.arange(0.0, 0.96, 0.05)),
                 key=lambda x: x[1]["f1"])
    return dict(threshold=thr, **{k: r[k] for k in ("precision", "recall", "f1", "ap50", "count_mae")})


def run_C2(width):
    from scripts.train_scorer import main as train
    sc = json.load(open(ROOT / "results/scorer.json"))
    r = train(dict(sc["pipeline"], work_width=width), save=False, verbose=False)
    v = r["val"]
    return dict(threshold=r["threshold"], cand_recall_train=r["cand_recall_train"],
                **{k: v[k] for k in ("precision", "recall", "f1", "ap50", "count_mae")})


if __name__ == "__main__":
    m, width = sys.argv[1], int(sys.argv[2])
    t = time.time()
    r = dict(globals()[f"run_{m}"](width), minutes=(time.time() - t) / 60)
    out = json.load(open(OUT)) if OUT.exists() else {}
    out[f"{m} @ {width}px"] = r
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"{m} @ {width}px", {k: round(v, 3) for k, v in r.items()}, flush=True)
