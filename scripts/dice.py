"""Dice score on the eggs I traced by hand (data/masks.json).

For each traced egg we find the detection that overlaps it best (IoU >= 0.5 with its box):
  classical C : mask = the fitted ellipse  (the shape prior gives the segmentation for free)
  YOLO        : YOLO gives only a box -> mask = the ellipse inside the box (best we can do)
  box         : mask = the full box (to show how much better an ellipse is than a box)
A missed egg gets Dice = 0 (so Dice also punishes missed eggs).

Dice = 2 * |A and B| / (|A| + |B|)
Run:  python scripts/dice.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.metrics import dice, iou  # noqa: E402

masks = json.load(open(ROOT / "data/masks.json"))
per = {m: json.load(open(ROOT / f"results/per_image_{m}.json")) for m in ("C", "Y")}
ell = json.load(open(ROOT / "results/ellipses_C.json"))           # classical ellipses per image
yolo_thr = json.load(open(ROOT / "results/yolo_threshold.json"))["conf"]


def ellipse_in_box(shape, b):
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, (((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), (b[2] - b[0], b[3] - b[1]), 0), 1, -1)
    return m


rows = {"C (ellipse)": [], "YOLO (ellipse in box)": [], "YOLO (box)": []}
for key, poly in masks.items():
    if poly is None:
        continue
    name, i = key.split("#")
    img = cv2.imread(str(ROOT / "data/raw" / name))
    H, W = img.shape[:2]
    truth = np.zeros((H, W), np.uint8)
    cv2.fillPoly(truth, [np.round(np.array(poly)).astype(np.int32)], 1)
    gt_box = per["C"][name]["gts"][int(i)]
    # classical
    best = max(ell.get(name, []), key=lambda e: iou(e["box"], gt_box), default=None)
    if best is not None and iou(best["box"], gt_box) >= 0.5:
        m = np.zeros((H, W), np.uint8)
        (cx, cy), (d1, d2), a = best["ellipse"]
        cv2.ellipse(m, ((cx, cy), (d1, d2), a), 1, -1)
        rows["C (ellipse)"].append(dice(m, truth))
    else:
        rows["C (ellipse)"].append(0.0)
    # YOLO
    yd = [b for b, s in per["Y"][name]["dets"] if s >= yolo_thr]
    by = max(yd, key=lambda b: iou(b, gt_box), default=None)
    if by is not None and iou(by, gt_box) >= 0.5:
        rows["YOLO (ellipse in box)"].append(dice(ellipse_in_box((H, W), by), truth))
        bm = np.zeros((H, W), np.uint8)
        cv2.rectangle(bm, (int(by[0]), int(by[1])), (int(by[2]), int(by[3])), 1, -1)
        rows["YOLO (box)"].append(dice(bm, truth))
    else:
        rows["YOLO (ellipse in box)"].append(0.0)
        rows["YOLO (box)"].append(0.0)

out = {}
for k, v in rows.items():
    v = np.array(v)
    found = v[v > 0]
    out[k] = dict(n=len(v), dice_all=float(v.mean()), dice_found_only=float(found.mean()) if len(found) else 0.0,
                  found=int((v > 0).sum()))
    print(f"{k:24s} Dice (missed = 0): {v.mean():.3f}   Dice on found eggs only: {out[k]['dice_found_only']:.3f}"
          f"   found {out[k]['found']}/{len(v)}")
json.dump(out, open(ROOT / "results/dice.json", "w"), indent=1)
