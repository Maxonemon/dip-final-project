"""Fair tuning: every classical method gets the same procedure.

1. A grid of settings (listed below, written BEFORE looking at the results).
2. Each setting runs on the same 120 training images; we keep the setting with the best F1.
3. (Score threshold is then chosen on the validation images, in evaluate / train_scorer.)
Test images are never used here.

Run:  python scripts/tune.py A        -> results/tuning_A.json (all settings + the best)
"""
import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.run_classical import load_split  # noqa: E402
from src import baseline_watershed  # noqa: E402
from src.metrics import evaluate  # noqa: E402

GRIDS = {
    # method A: threshold + watershed. 2 x 3 x 2 x 2 x 2 = 48 settings
    "A": dict(contrast=[0, 1], thresh_offset=[-15, 0, 15], close_px=[3, 7],
              ws_min_dist=[0.6, 1.5], fit_min=[0.75, 0.88]),
}
N_TRAIN = 120
_data = None


def _init():
    global _data
    _data = [(cv2.imread(str(p)), g) for p, g in load_split("train")[:N_TRAIN]]


def run_A(setting):
    prior = json.load(open(ROOT / "results/shape_prior.json"))
    p = dict(baseline_watershed.PARAMS, **prior, **setting)
    per = [([(d["box"], d["score"]) for d in baseline_watershed.run(img, p)], g) for img, g in _data]
    r = evaluate(per)
    return setting, {k: r[k] for k in ("precision", "recall", "f1", "ap50", "count_mae")}


if __name__ == "__main__":
    m = sys.argv[1]
    grid = GRIDS[m]
    settings = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    with Pool(2, initializer=_init) as pool:
        rows = []
        for i, (s, r) in enumerate(pool.imap_unordered(globals()[f"run_{m}"], settings), 1):
            rows.append(dict(setting=s, **r))
            print(i, len(settings), s, {k: round(v, 3) for k, v in r.items()}, flush=True)
    rows.sort(key=lambda r: -r["f1"])
    json.dump(dict(n_train_images=N_TRAIN, n_settings=len(settings), best=rows[0], all=rows),
              open(ROOT / f"results/tuning_{m}.json", "w"), indent=1)
    print("BEST", rows[0])
