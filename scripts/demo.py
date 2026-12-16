"""LIVE DEMO: run the classical pipeline on ANY image and save a picture of every step.

Examples (in class):
  python scripts/demo.py data/raw/9227.jpg
  python scripts/demo.py my_new_image.jpg --set support_min=0.7
  python scripts/demo.py my_new_image.jpg --set axis_min=0.05 axis_max=0.2 score_min=0.6
  python scripts/demo.py my_new_image.jpg --yolo          (also run YOLO, side by side)
  python scripts/demo.py my_new_image.jpg --set regions=false   (switch off the watershed candidates)

Output: results/demo/<image name>_steps.jpg  (6 panels) and the egg count printed.
Panels: 1 original | 2 flat-field | 3 edges | 4 all ellipse candidates (colour = support)
        5 candidates kept by the scorer | 6 final eggs (green) [+ YOLO boxes in blue]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.ellipses import edges_and_gradient  # noqa: E402
from src.pipeline import load_params, run  # noqa: E402


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--set", nargs="*", default=[], help="change parameters, e.g. support_min=0.7")
    ap.add_argument("--yolo", action="store_true")
    a = ap.parse_args()
    extra = {}
    for kv in a.set:
        k, v = kv.split("=")
        extra[k] = v.lower() == "true" if v.lower() in ("true", "false") else float(v)   # on/off or a number
    p = load_params(extra)
    img = cv2.imread(a.image)
    if img is None:
        sys.exit(f"cannot read {a.image}")
    eggs, d = run(img, extra, debug=True)
    s, small = d["scale"], d["small"]

    lo, hi, blur = p["edge_settings"][0]
    e, *_ = edges_and_gradient(d["grey"], lo, hi, blur, p["grad_blur"])
    cand = small.copy()
    for c in d["candidates"]:
        col = (0, int(255 * c["support"]), int(255 * (1 - c["support"])))   # red = low support, green = high
        cv2.ellipse(cand, c["ellipse"], col, 3)
    kept = small.copy()
    for c in d["kept"]:
        cv2.ellipse(kept, c["ellipse"], (0, 255, 0), 4)
        x1, y1 = int(c["box"][0]), int(c["box"][1])
        cv2.putText(kept, f"{c['score']:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    final = small.copy()
    for g in eggs:
        (cx, cy), (d1, d2), ang = g["ellipse"]
        cv2.ellipse(final, ((cx * s, cy * s), (d1 * s, d2 * s), ang), (0, 255, 0), 4)
    title6 = f"6 final: {len(eggs)} eggs (classical)"
    if a.yolo:
        from ultralytics import YOLO
        w = ROOT / "runs/yolo_egg_gpu/weights/best.pt"   # 150 epochs on GPU; falls back to the 30-epoch CPU model
        w = w if w.exists() else ROOT / "runs/yolo_egg/weights/best.pt"
        r = YOLO(str(w)).predict(img, imgsz=640, verbose=False, device="cpu")[0]
        import json
        conf = json.load(open(ROOT / "results/yolo_threshold.json"))["conf"]
        n = 0
        for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            if c >= conf:
                n += 1
                cv2.rectangle(final, (int(b[0] * s), int(b[1] * s)), (int(b[2] * s), int(b[3] * s)), (255, 0, 0), 4)
        title6 += f" | {n} (YOLO, blue)"
        print(f"YOLO found {n} eggs")
    panels = [label(small, "1 original"), label(d["flat"], "2 flat-field (even light)"),
              label(cv2.cvtColor(e, cv2.COLOR_GRAY2BGR), "3 Canny edges"),
              label(cand, f"4 ellipse candidates: {len(d['candidates'])}"),
              label(kept, f"5 kept by scorer (score >= {p['score_min']})"), label(final, title6)]
    h = 420
    panels = [cv2.resize(x, (int(x.shape[1] * h / x.shape[0]), h)) for x in panels]
    sheet = np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])])
    out = ROOT / "results" / "demo" / (Path(a.image).stem + "_steps.jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet)
    print(f"Classical pipeline found {len(eggs)} eggs. Picture: {out}")
    for i, g in enumerate(eggs, 1):
        (cx, cy), (d1, d2), _ = g["ellipse"]
        print(f"  egg {i}: centre ({cx:.0f}, {cy:.0f}) px, axes {max(d1, d2):.0f} x {min(d1, d2):.0f} px, score {g['score']:.2f}")


if __name__ == "__main__":
    main()
