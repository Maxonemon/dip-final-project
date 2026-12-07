"""Draw test images with: real eggs (red boxes), correct detections (green), false alarms (magenta).
Run:  python scripts/show_failures.py C 7082.jpg 6985.jpg ...   -> results/failures/<method>_<image>.jpg"""
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.metrics import iou  # noqa: E402

m = sys.argv[1]
per = json.load(open(ROOT / f"results/per_image_{m}.json"))
thr = json.load(open(ROOT / "results/yolo_threshold.json"))["conf"] if m == "Y" else 0.0
out = ROOT / "results/failures"
out.mkdir(parents=True, exist_ok=True)
for name in sys.argv[2:]:
    img = cv2.imread(str(ROOT / "data/raw" / name))
    t = max(2, img.shape[1] // 250)
    v = per[name]
    for g in v["gts"]:
        cv2.rectangle(img, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (0, 0, 255), t)
    for b, s in v["dets"]:
        if s < thr:
            continue
        ok = any(iou(b, g) >= 0.5 for g in v["gts"])
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0) if ok else (255, 0, 255), t)
    cv2.imwrite(str(out / f"{m}_{name}"), img)
    print(name, "real", len(v["gts"]), "found", sum(1 for _, s in v["dets"] if s >= thr))
