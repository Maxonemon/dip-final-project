"""Dice WITHOUT hand-traced masks (a stand-in until data/masks.json exists).

The dataset gives boxes, not masks. Helminth eggs are close to ellipses, so the stand-in
"true egg region" is the ellipse that fits inside the true box (axis-aligned).

For each true egg we take the detection that overlaps its box best (IoU >= 0.5):
  classical C2 : mask = the fitted ellipse (rotated, from the shape prior)
  YOLO         : mask = the ellipse inside the predicted box
A missed egg gets Dice = 0.

Careful when you read the numbers:
  the stand-in truth is axis-aligned, like YOLO's ellipse-in-box, so this measure FAVOURS YOLO a little.
  The real Dice (scripts/dice.py) needs eggs traced by hand.

Dice = 2 * |A and B| / (|A| + |B|)
Run:  python scripts/dice_proxy.py          -> results/dice_proxy.json
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.metrics import dice, iou  # noqa: E402

R = ROOT / "results"


def ellipse_in_box(shape, b):
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, (((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), ((b[2] - b[0]), (b[3] - b[1])), 0), 1, -1)
    return m


def rotated(shape, e):
    m = np.zeros(shape, np.uint8)
    (cx, cy), (d1, d2), a = e
    cv2.ellipse(m, ((cx, cy), (d1, d2), a), 1, -1)
    return m


def run(methods):
    gts = json.load(open(R / "per_image_C.json"))           # same true boxes for every method
    out = {}
    for label, get in methods.items():
        vals = []
        for name, d in gts.items():
            if not d["gts"]:
                continue
            W, H = Image.open(ROOT / "data/raw" / name).size
            for g in d["gts"]:
                cands = get(name)                             # list of (box, mask_fn)
                best = max(cands, key=lambda c: iou(c[0], g), default=None)
                if best is None or iou(best[0], g) < 0.5:
                    vals.append(0.0)
                    continue
                vals.append(dice(best[1]((H, W)), ellipse_in_box((H, W), g)))
        v = np.array(vals)
        f = v[v > 0]
        out[label] = dict(eggs=len(v), found=int(len(f)), dice_all=round(float(v.mean()), 3),
                          dice_found_only=round(float(f.mean()), 3) if len(f) else 0.0)
        print(f"{label:28s} Dice (missed = 0) {out[label]['dice_all']:.3f}   "
              f"on found eggs {out[label]['dice_found_only']:.3f}   found {len(f)}/{len(v)}")
    return out


def c2_getter():
    ell = json.load(open(R / "ellipses_C.json"))
    thr = json.load(open(R / "scorer.json"))["score_min"]
    return lambda n: [(e["box"], (lambda s, e=e: rotated(s, e["ellipse"]))) for e in ell.get(n, []) if e["score"] >= thr]


def yolo_getter(per_file, thr):
    per = json.load(open(R / per_file))
    return lambda n: [(b, (lambda s, b=b: ellipse_in_box(s, b))) for b, c in per[n]["dets"] if c >= thr]


if __name__ == "__main__":
    methods = {"C2 (fitted ellipse)": c2_getter()}
    extra = json.load(open(R / "dice_proxy_methods.json")) if (R / "dice_proxy_methods.json").exists() else \
        {"YOLO (ellipse in box)": ["per_image_Y.json", json.load(open(R / "yolo_threshold.json"))["conf"]]}
    for label, (f, thr) in extra.items():
        methods[label] = yolo_getter(f, thr)
    json.dump(run(methods), open(R / "dice_proxy.json", "w"), indent=1)
