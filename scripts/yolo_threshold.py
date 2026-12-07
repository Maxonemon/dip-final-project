"""Choose YOLO's confidence threshold on the VALIDATION images (best F1), like we did for the classical scorer.
mAP does not need a threshold, but precision / recall / F1 / egg count do."""
import json
import sys
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.run_classical import load_split  # noqa: E402
from src.metrics import evaluate  # noqa: E402

model = YOLO(str(ROOT / "runs/yolo_egg/weights/best.pt"))
per = []
for p, g in load_split("val"):
    r = model.predict(str(p), imgsz=640, conf=0.001, verbose=False, device="cpu")[0]
    per.append(([(tuple(b.tolist()), float(c)) for b, c in zip(r.boxes.xyxy, r.boxes.conf)], g))
best = max(((float(round(t, 2)), evaluate(per, score_min=t)) for t in np.arange(0.05, 0.96, 0.05)),
           key=lambda x: x[1]["f1"])
print(f"best conf on validation: {best[0]} -> F1 {best[1]['f1']:.3f}")
json.dump(dict(conf=best[0]), open(ROOT / "results/yolo_threshold.json", "w"))
