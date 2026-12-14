"""Try YOLO inference variants on the VALIDATION images (no retraining):
  - input size 640 (as trained), 960, 1280
  - tiled inference: cut the image into 2x2 overlapping tiles at 640, run YOLO on each
    tile, put the boxes back in image coordinates, merge duplicates with NMS
    (this is the idea of SAHI: small objects become bigger inside each tile)
For each variant the confidence threshold is chosen on validation (best F1).

Run:  python scripts/yolo_variants.py [weights.pt]   -> results/yolo_variants_val.json
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.run_classical import load_split  # noqa: E402
from src.metrics import evaluate  # noqa: E402


def predict(model, img, imgsz):
    r = model.predict(img, imgsz=imgsz, conf=0.001, verbose=False, device="cpu")[0]
    return [(tuple(b.tolist()), float(c)) for b, c in zip(r.boxes.xyxy, r.boxes.conf)]


def nms_merge(dets, iou=0.5):
    if not dets:
        return []
    b = torch.tensor([d[0] for d in dets], dtype=torch.float32)
    s = torch.tensor([d[1] for d in dets], dtype=torch.float32)
    keep = torchvision.ops.nms(b, s, iou)
    return [dets[i] for i in keep.tolist()]


def predict_tiled(model, img, imgsz=640, overlap=0.25):
    """Full image + 2x2 overlapping tiles. A box cut by a tile edge is dropped when
    it touches that inner edge (the full-image pass or the other tile has it whole)."""
    H, W = img.shape[:2]
    out = predict(model, img, imgsz)
    th, tw = int(H / (2 - overlap)), int(W / (2 - overlap))
    for y0 in (0, H - th):
        for x0 in (0, W - tw):
            tile = img[y0:y0 + th, x0:x0 + tw]
            for (x1, y1, x2, y2), c in predict(model, tile, imgsz):
                edge = 4
                inner_cut = ((x0 > 0 and x1 < edge) or (y0 > 0 and y1 < edge) or
                             (x0 + tw < W and x2 > tw - edge) or (y0 + th < H and y2 > th - edge))
                if not inner_cut:
                    out.append(((x1 + x0, y1 + y0, x2 + x0, y2 + y0), c))
    return nms_merge(out)


def best_threshold(per):
    return max(((float(round(t, 2)), evaluate(per, score_min=t)) for t in np.arange(0.05, 0.96, 0.05)),
               key=lambda x: x[1]["f1"])


if __name__ == "__main__":
    weights = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "runs/yolo_egg/weights/best.pt")
    model = YOLO(weights)
    data = [(cv2.imread(str(p)), g) for p, g in load_split("val")]
    variants = {"imgsz 640": lambda im: predict(model, im, 640),
                "imgsz 960": lambda im: predict(model, im, 960),
                "imgsz 1280": lambda im: predict(model, im, 1280),
                "tiled 2x2 @640": lambda im: predict_tiled(model, im, 640)}
    out = {}
    for name, fn in variants.items():
        per = [(fn(im), g) for im, g in data]
        thr, r = best_threshold(per)
        out[name] = dict(threshold=thr, **{k: r[k] for k in ("precision", "recall", "f1", "ap50", "count_mae")})
        print(f"{name:16s} thr {thr:.2f}  P {r['precision']:.3f} R {r['recall']:.3f} F1 {r['f1']:.3f} "
              f"AP {r['ap50']:.3f} count {r['count_mae']:.2f}", flush=True)
    json.dump(dict(weights=weights, variants=out), open(ROOT / "results/yolo_variants_val.json", "w"), indent=1)
