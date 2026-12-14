"""Upgrade 3: HYBRID = classical C2 + YOLO together. Tuned on VALIDATION only.

Two simple ways to merge the two lists of boxes on one image:
  add : keep YOLO boxes with conf >= ty; ADD classical eggs with score >= tc that no YOLO box
        already covers (IoU > 0.3 with any YOLO box with conf >= 0.05).
        Idea: classical finds some small clean eggs that YOLO misses (image 5170).
  wbf : weighted box fusion. Boxes of both methods that overlap (IoU > 0.55) are one egg:
        fused box = score-weighted mean of the boxes, fused score = (sum of scores) / 2.
        An egg seen by only one method keeps half its score, so it needs to be very sure.

Run:  python scripts/hybrid.py val  [yolo weights] [imgsz]   -> chooses settings, results/hybrid.json
      python scripts/hybrid.py test [yolo weights] [imgsz]   -> uses the saved settings on test
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.run_classical import load_split  # noqa: E402
from src import pipeline  # noqa: E402
from src.metrics import evaluate, iou  # noqa: E402

CACHE = ROOT / "results/cache"


def cached(name, fn):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{name}.json"
    if f.exists():
        return json.load(open(f))
    out = fn()
    json.dump(out, open(f, "w"))
    return out


def classical_dets(split):
    return cached(f"C2_{split}", lambda: {p.name: [[list(map(float, d["box"])), d["score"]]
                                                   for d in pipeline.run(cv2.imread(str(p)), dict(score_min=0.0))]
                                          for p, _ in load_split(split)})


def yolo_dets(split, weights, imgsz):
    def run():
        from ultralytics import YOLO
        m = YOLO(weights)
        out = {}
        for p, _ in load_split(split):
            r = m.predict(str(p), imgsz=imgsz, conf=0.001, verbose=False, device="cpu")[0]
            out[p.name] = [[b.tolist(), float(c)] for b, c in zip(r.boxes.xyxy, r.boxes.conf)]
        return out
    return cached(f"Y_{Path(weights).parent.parent.name}_{imgsz}_{split}", run)


def fuse_add(y, c, ty, tc):
    keep = [(b, s) for b, s in y if s >= ty]
    for b, s in c:
        if s >= tc and all(iou(b, yb) <= 0.3 for yb, ys in y if ys >= 0.05):
            keep.append((b, s))
    return keep


def fuse_wbf(y, c, thr=0.55):
    boxes = [(b, s, "Y") for b, s in y if s >= 0.05] + [(b, s, "C") for b, s in c if s >= 0.05]
    boxes.sort(key=lambda t: -t[1])
    clusters = []
    for b, s, src in boxes:
        for cl in clusters:
            if iou(b, cl["box"]) > thr and src not in cl["srcs"]:
                cl["members"].append((b, s))
                cl["srcs"].add(src)
                w = np.array([m[1] for m in cl["members"]])
                cl["box"] = tuple((np.array([m[0] for m in cl["members"]]) * w[:, None]).sum(0) / w.sum())
                break
        else:
            clusters.append(dict(box=tuple(b), members=[(b, s)], srcs={src}))
    return [(cl["box"], sum(m[1] for m in cl["members"]) / 2) for cl in clusters]


def score(split, y, c, mode, ty=0.0, tc=0.0, thr=None):
    gts = {p.name: g for p, g in load_split(split)}
    per = []
    for n, g in gts.items():
        d = fuse_add(y[n], c[n], ty, tc) if mode == "add" else fuse_wbf(y[n], c[n])
        per.append((d, g))
    if thr is None:
        return max(((float(round(t, 2)), evaluate(per, score_min=t)) for t in np.arange(0.0, 0.96, 0.05)),
                   key=lambda x: x[1]["f1"])
    return thr, evaluate(per, score_min=thr)


if __name__ == "__main__":
    split = sys.argv[1]
    weights = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "runs/yolo_egg/weights/best.pt")
    imgsz = int(sys.argv[3]) if len(sys.argv) > 3 else 640
    y, c = yolo_dets(split, weights, imgsz), classical_dets(split)
    key = f"{Path(weights).parent.parent.name}@{imgsz}"
    path = ROOT / "results/hybrid.json"
    saved = json.load(open(path)) if path.exists() else {}
    if split == "val":
        res = {}
        for ty in (0.3, 0.4, 0.5):
            for tc in (0.85, 0.9, 0.95):
                _, r = score("val", y, c, "add", ty, tc, thr=0.0)
                res[f"add ty={ty} tc={tc}"] = dict(mode="add", ty=ty, tc=tc, thr=0.0, f1=r["f1"],
                                                    precision=r["precision"], recall=r["recall"])
        thr, r = score("val", y, c, "wbf")
        res["wbf"] = dict(mode="wbf", thr=thr, f1=r["f1"], precision=r["precision"], recall=r["recall"])
        for k, v in res.items():
            print(f"{k:24s} P {v['precision']:.3f} R {v['recall']:.3f} F1 {v['f1']:.3f}")
        best = max(res.items(), key=lambda kv: kv[1]["f1"])
        saved[key] = dict(val=res, best=best[0], best_settings=best[1])
        print("BEST on val:", best[0], round(best[1]["f1"], 3))
    else:
        b = saved[key]["best_settings"]
        thr, r = score("test", y, c, b["mode"], b.get("ty", 0), b.get("tc", 0), thr=b["thr"])
        saved[key]["test"] = {k: r[k] for k in ("precision", "recall", "f1", "ap50", "count_mae", "tp", "fp", "fn")}
        print("TEST", saved[key]["best"], {k: round(v, 3) for k, v in saved[key]["test"].items()})
    json.dump(saved, open(path, "w"), indent=1)
