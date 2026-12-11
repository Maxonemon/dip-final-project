"""Learn the scorer (logistic regression) and choose the final threshold.

1. Run steps 1-4 of the pipeline on the TRAINING images -> candidates + 9 descriptors.
2. Label each candidate: 1 if it overlaps a real egg box with IoU >= 0.5, else 0.
3. Fit a logistic regression (class_weight="balanced": there are many more 0s than 1s).
4. On the VALIDATION images, try thresholds 0.05..0.95 and keep the one with the best F1.
Test images are never used here.

Run:  python scripts/train_scorer.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.run_classical import load_split  # noqa: E402
from src.descriptors import ALL_FEATURES, FEATURES  # noqa: E402
from src.metrics import evaluate, iou  # noqa: E402
from src.pipeline import candidates_with_features, load_params, logistic_score  # noqa: E402
from src.ellipses import nms  # noqa: E402


def collect(split, p):
    rows = []
    for img_path, gts in load_split(split):
        s, cands, _ = candidates_with_features(cv2.imread(str(img_path)), p)
        for c in cands:   # back to original pixels to compare with the XML boxes
            c["box"] = tuple(v / s for v in c["box"])
        rows.append((cands, gts))
    return rows


PIPELINE_KEYS = ("edge_settings", "small_scale", "small_axis_max", "regions", "texture")


def main(overrides=None, save=True, verbose=True):
    """overrides: pipeline settings to try (e.g. dict(regions=True)). save=False: only report."""
    p = load_params(dict(overrides or {}, score_min=0.0))
    feats = ALL_FEATURES if p.get("texture") else FEATURES
    train, val = collect("train", p), collect("val", p)
    X, y = [], []
    for cands, gts in train:
        for c in cands:
            X.append([c["features"][k] for k in feats])
            y.append(int(any(iou(c["box"], g) >= 0.5 for g in gts)))
    X, y = np.array(X), np.array(y)
    mean, std = X.mean(0), X.std(0) + 1e-9
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit((X - mean) / std, y)
    scorer = dict(features=feats, weights=clf.coef_[0].tolist(), bias=float(clf.intercept_[0]),
                  mean=mean.tolist(), std=std.tolist())
    n_gt = sum(len(g) for _, g in train)
    cand_recall = y.sum() / n_gt
    if verbose:
        print(f"train: {len(y)} candidates, {y.sum()} are real eggs (candidate recall {cand_recall:.2f})")
        print("weights (bigger = more important; + means 'more egg-like when larger'):")
        for k, w in sorted(zip(feats, scorer["weights"]), key=lambda t: -abs(t[1])):
            print(f"  {k:11s} {w:+.2f}")

    best = None
    for thr in np.arange(0.05, 0.96, 0.05):
        per = []
        for cands, gts in val:
            sc = [dict(c, score=logistic_score(c["features"], scorer)) for c in cands]
            kept = nms([c for c in sc if c["score"] >= thr], p["nms_iou"])
            per.append(([(c["box"], c["score"]) for c in kept], gts))
        r = evaluate(per)
        if best is None or r["f1"] > best[1]["f1"]:
            best = (float(round(thr, 2)), r)
    scorer["score_min"] = best[0]
    scorer["pipeline"] = {k: p[k] for k in PIPELINE_KEYS}
    if verbose:
        print(f"best threshold on validation: {best[0]}  ->  F1 {best[1]['f1']:.3f}, "
              f"precision {best[1]['precision']:.3f}, recall {best[1]['recall']:.3f}")
    if save:
        json.dump(scorer, open(ROOT / "results" / "scorer.json", "w"), indent=1)
    return dict(cand_recall_train=float(cand_recall), val=best[1], threshold=best[0],
                n_candidates_train=int(len(y)))


if __name__ == "__main__":
    main()
