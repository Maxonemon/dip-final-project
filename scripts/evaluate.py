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


def params_A():
    """Method A with the best setting from scripts/tune.py A (same tuning budget as C)."""
    p = dict(baseline_watershed.PARAMS, **json.load(open(ROOT / "results/shape_prior.json")))
    tuned = ROOT / "results/tuning_A.json"
    if tuned.exists():
        p.update(json.load(open(tuned))["best"]["setting"])
    return p


def method_A(img):
    return [(d["box"], d["score"]) for d in baseline_watershed.run(img, params_A())]


BASE = dict(edge_settings=[(30, 80, 1.5), (15, 40, 1.5), (30, 80, 3.0)], regions=False, small_scale=False,
            texture=False)
SCORER_C1 = json.load(open(ROOT / "results/scorer_C1.json"))


def method_B(img):
    return [(d["box"], d["score"]) for d in pipeline.run(img, dict(BASE, use_scorer=False, score_min=0.8), scorer=None)]


def method_C1(img):
    """First version of C (before the fair-tuning round)."""
    p = dict(BASE, score_min=SCORER_C1["score_min"])
    return [(d["box"], d["score"]) for d in pipeline.run(img, p, scorer=SCORER_C1)]


ELLIPSES = []   # method C also keeps its ellipses (they are the segmentation, used by dice.py)


def method_C(img):
    """Final classical method C2: C + adaptive edges + watershed region candidates (results/scorer.json)."""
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


METHODS = dict(A=method_A, B=method_B, C1=method_C1, C=method_C, C_no_prior=method_C_no_prior, Y=method_Y)
NAMES = dict(A="A: threshold + watershed (tuned)", B="B: edge ellipses + vote + size prior",
             C1="C1: B + descriptors + scorer", C="C2 (final): C1 + adaptive edges + watershed regions",
             C_no_prior="C2 without size prior", Y="YOLOv8n (deep)")


THRESHOLDS = ROOT / "results/val_thresholds.json"


def threshold(m):
    if m == "Y":
        return json.load(open(ROOT / "results/yolo_threshold.json"))["conf"]
    return json.load(open(THRESHOLDS)).get(m, 0.0) if THRESHOLDS.exists() else 0.0


def choose_val_threshold(m):
    """For methods whose score is not yet thresholded (A): pick the score threshold with the best F1 on val."""
    import numpy as np
    per = [(METHODS[m](cv2.imread(str(p))), g) for p, g in load_split("val")]
    best = max(((float(round(t, 2)), evaluate(per, score_min=t)) for t in np.arange(0.0, 0.96, 0.05)),
               key=lambda x: x[1]["f1"])
    d = json.load(open(THRESHOLDS)) if THRESHOLDS.exists() else {}
    d[m] = best[0]
    json.dump(d, open(THRESHOLDS, "w"), indent=1)
    print(f"{m}: best score threshold on validation = {best[0]} (F1 {best[1]['f1']:.3f})")


def main(which):
    data = [(p, g, cv2.imread(str(p))) for p, g in load_split("test")]
    out = json.load(open(ROOT / "results/test_results.json")) if (ROOT / "results/test_results.json").exists() else {}
    for m in which:
        t = time.time()
        per = [(METHODS[m](img), g) for p, g, img in data]
        sec = (time.time() - t) / len(data)
        thr = threshold(m)   # chosen on validation (0 = the method already applied its own threshold)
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
    if len(sys.argv) > 2 and sys.argv[1] == "--val-threshold":
        choose_val_threshold(sys.argv[2])
    else:
        main(sys.argv[1:] or list(METHODS))
