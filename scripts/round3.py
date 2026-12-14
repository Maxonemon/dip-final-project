"""Round 3 = the same three upgrades for every method, then ONE test run.

  1. bigger input  : A at 1536 px (best on validation, see results/resolution_val.json).
                     C2 stays at 1024 px (1536 px was worse on validation).
  2. more training : YOLOv8n 150 epochs on a GPU (Colab T4) with augmentation, at 640 px and 1024 px.
                     Its detections were saved on Colab (conf >= 0.01) into results/cache/Y_e150_*.json,
                     because the weights could not be downloaded from the browser pane.
  3. fusion        : YOLO + C2, settings chosen on validation (scripts/hybrid.py).

Every choice (resolution, YOLO threshold, fusion) is made on VALIDATION. The test set is read once here.
Round 2 numbers stay in results/v2/.  Run:  python scripts/round3.py  -> results/round3.json + results/round3_table.md
"""
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.run_classical import load_split  # noqa: E402
from src.metrics import evaluate  # noqa: E402

R = ROOT / "results"
CACHE = R / "cache"


def keep_round2():
    v2 = R / "v2"
    if not v2.exists():
        v2.mkdir()
        for f in ("test_results.json", "test_table.md"):
            shutil.copy(R / f, v2 / f)


def best_threshold(per):
    return max(((float(round(t, 2)), evaluate(per, score_min=t)) for t in np.arange(0.05, 0.96, 0.05)),
               key=lambda x: x[1]["f1"])


def yolo_from_cache(run, size):
    out = {}
    for split in ("val", "test"):
        d = json.load(open(CACHE / f"Y_{run}_{size}_{split}.json"))
        out[split] = [(d[p.name], g) for p, g in load_split(split)]
    thr, v = best_threshold(out["val"])
    t = evaluate(out["test"], score_min=thr)
    t.update(threshold=thr, val_f1=v["f1"], sec_per_image=None)
    test_per = {p.name: dict(dets=d, gts=g) for (p, _), (d, g) in zip(load_split("test"), out["test"])}
    json.dump(test_per, open(R / f"per_image_Y_{run}.json", "w"))
    return t


def a_at(width):
    from scripts.evaluate import params_A
    from src import baseline_watershed
    p = dict(params_A(), work_width=width)
    thr = json.load(open(R / "resolution_val.json"))[f"A @ {width}px"]["threshold"]
    data = [(cv2.imread(str(f)), g) for f, g in load_split("test")]
    t0 = time.time()
    per = [([(d["box"], d["score"]) for d in baseline_watershed.run(img, p)], g) for img, g in data]
    r = evaluate(per, score_min=thr)
    r.update(threshold=thr, sec_per_image=(time.time() - t0) / len(data))
    return r


if __name__ == "__main__":
    keep_round2()
    out = json.load(open(R / "round3.json")) if (R / "round3.json").exists() else {}
    todo = sys.argv[1:] or ["A1536", "Y640", "Y1024"]
    if "A1536" in todo:
        out["A tuned @ 1536 px"] = a_at(1536)
    if "Y640" in todo:
        out["YOLOv8n GPU 150 ep @ 640"] = yolo_from_cache("e150_640", 640)
    if "Y1024" in todo:
        out["YOLOv8n GPU 150 ep @ 1024"] = yolo_from_cache("e150_1024", 1024)
    json.dump(out, open(R / "round3.json", "w"), indent=1)
    for k, r in out.items():
        print(f"{k:28s} P {r['precision']:.3f} R {r['recall']:.3f} F1 {r['f1']:.3f} AP {r['ap50']:.3f} "
              f"count {r['count_mae']:.2f} thr {r.get('threshold')}")
