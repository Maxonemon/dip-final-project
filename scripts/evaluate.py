"""Final comparison on the TEST images (never used for tuning).

Methods:
  A  threshold + watershed + ellipse rules        (first classical try, no voting)
  B  edges + ellipse fit + Hough vote + size prior (score = support only)
  C  B + 9 descriptors + logistic scorer           (full classical method)
  C- C without the size prior                      (ablation: does the prior help?)
  Y  YOLOv8n trained on the same training images   (deep baseline)

Writes results/test_results.json, results/test_table.md and results/per_image_*.json.
Run:  python scripts/evaluate.py
"""
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.run_classical import load_split  # noqa: E402
from src import baseline_watershed, pipeline  # noqa: E402
from src.metrics import evaluate  # noqa: E402


def method_A(img):
    p = dict(baseline_watershed.PARAMS, **json.load(open(ROOT / "results/shape_prior.json")))
    return [(d["box"], d["score"]) for d in baseline_watershed.run(img, p)]


def method_B(img):
    return [(d["box"], d["score"]) for d in pipeline.run(img, dict(use_scorer=False, score_min=0.8))]


ELLIPSES = []   # method C also keeps its ellipses (they are the segmentation, used by dice.py)


def method_C(img):
    eggs = pipeline.run(img)
    ELLIPSES.append([dict(box=list(d["box"]), ellipse=d["ellipse"], score=d["score"]) for d in eggs])
    return [(d["box"], d["score"]) for d in eggs]


def method_C_no_prior(img):
    return [(d["box"], d["score"]) for d in pipeline.run(img, dict(axis_min=0.01, axis_max=0.95))]


_yolo = None


def method_Y(img):
    global _yolo
    if _yolo is None:
        from ultralytics import YOLO
        _yolo = YOLO(str(ROOT / "runs/yolo_egg/weights/best.pt"))
    r = _yolo.predict(img, imgsz=640, conf=0.001, verbose=False, device="cpu")[0]
    return [(tuple(b.tolist()), float(c)) for b, c in zip(r.boxes.xyxy, r.boxes.conf)]


METHODS = dict(A=method_A, B=method_B, C=method_C, C_no_prior=method_C_no_prior, Y=method_Y)
NAMES = dict(A="A: threshold + watershed", B="B: edge ellipses + vote + size prior",
             C="C: B + descriptors + scorer", C_no_prior="C without size prior", Y="YOLOv8n (deep)")


def main(which):
    data = [(p, g, cv2.imread(str(p))) for p, g in load_split("test")]
    out = json.load(open(ROOT / "results/test_results.json")) if (ROOT / "results/test_results.json").exists() else {}
    for m in which:
        t = time.time()
        per = [(METHODS[m](img), g) for p, g, img in data]
        sec = (time.time() - t) / len(data)
        if m == "Y":   # YOLO keeps all boxes for AP; for P/R/F1/count we use the conf threshold chosen on val
            thr = json.load(open(ROOT / "results/yolo_threshold.json"))["conf"]
        else:
            thr = 0.0
        r = evaluate(per, score_min=thr)
        r["sec_per_image"] = sec
        out[m] = r
        json.dump({p.name: dict(dets=[[list(map(float, b)), s] for b, s in d], gts=g)
                   for (p, g, _), (d, _) in zip(data, per)},
                  open(ROOT / f"results/per_image_{m}.json", "w"))
        if m == "C":
            json.dump({p.name: e for (p, _, _), e in zip(data, ELLIPSES)},
                      open(ROOT / "results/ellipses_C.json", "w"))
        print(m, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    json.dump(out, open(ROOT / "results/test_results.json", "w"), indent=1)
    lines = ["| Method | Precision | Recall | F1 | mAP@0.5 | Count error (eggs/image) | Seconds/image |",
             "|---|---|---|---|---|---|---|"]
    for m in METHODS:
        if m in out:
            r = out[m]
            lines.append(f"| {NAMES[m]} | {r['precision']:.2f} | {r['recall']:.2f} | {r['f1']:.2f} | "
                         f"{r['ap50']:.2f} | {r['count_mae']:.2f} | {r['sec_per_image']:.2f} |")
    n = next(iter(out.values()))
    lines.append(f"\nTest set: {n['n_images']} images, {n['n_gt']} eggs. A detection counts if IoU >= 0.5.")
    (ROOT / "results/test_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:] or list(METHODS))
