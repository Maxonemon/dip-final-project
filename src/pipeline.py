"""The full classical pipeline (method C) - no neural network.

  1. resize to 1024 px wide      -> same working scale for every image
  2. flat-field correction       -> even light                         (flatfield.py)
  3. edges + ellipse fit + vote  -> candidates that look like ellipses (ellipses.py)
     + SIZE PRIOR                -> long axis must be in the learned range
  4. descriptors                 -> 9 numbers per candidate            (descriptors.py)
  5. scorer                      -> logistic regression gives a score 0..1
  6. keep score >= threshold, remove overlaps (NMS) -> final eggs + their ellipse = segmentation

Every knob is in PARAMS. results/shape_prior.json and results/scorer.json are
learned from the TRAINING images only (scripts/learn_prior.py, scripts/train_scorer.py).
"""
import json
from pathlib import Path

import cv2
import numpy as np

from .descriptors import FEATURES, describe
from .ellipses import candidates, gradient, nms
from .flatfield import flat_field

ROOT = Path(__file__).resolve().parent.parent

PARAMS = dict(
    work_width=1024,
    sigma_frac=0.08,                                   # flat-field blur
    edge_settings=[(30, 80, 1.5), (15, 40, 1.5), (30, 80, 3.0)],  # (Canny low, Canny high, blur)
    grad_blur=1.5,                                     # blur before the gradient used for voting
    min_arc=0.25,                                      # a chain must be >= 25% of the smallest egg's border
    align=0.9,                                         # vote YES if cos(gradient, normal) >= 0.9 (about 25 deg)
    grad_min=4.0,                                      # ... and the edge is at least this strong
    support_min=0.55,                                  # keep candidates with >= 55% YES votes
    ratio_max=2.6,                                     # long/short axis at most 2.6
    axis_min=0.03, axis_max=0.4,                       # size prior (overwritten by shape_prior.json)
    small_scale=False,                                 # fix (b): extra pass at 2x size for small eggs
    small_axis_max=0.08,                               #   ... only ellipses smaller than this (fraction of width)
    regions=False,                                     # fix (d): extra candidates from threshold + watershed
    texture=False,                                     # fix (c): scorer also uses in_edges, in_grad
    use_scorer=True,                                   # False = method B: score = support only
    score_min=0.5,                                     # final threshold (overwritten by scorer.json)
    nms_iou=0.3,
)


def load_params(extra=None):
    p = dict(PARAMS)
    for f in ("shape_prior.json", "scorer.json"):
        path = ROOT / "results" / f
        if path.exists():
            d = json.load(open(path))
            p.update({k: v for k, v in d.items() if k in ("axis_min", "axis_max", "score_min")})
            p.update(d.get("pipeline", {}))         # the fixes the scorer was trained with
    p.update(extra or {})
    return p


def load_scorer():
    path = ROOT / "results" / "scorer.json"
    return json.load(open(path)) if path.exists() else None


def logistic_score(f, sc):
    """score = 1 / (1 + exp(-(b + sum_i w_i * (x_i - mean_i) / std_i)))"""
    z = sc["bias"] + sum(w * (f[k] - m) / s for k, w, m, s in zip(sc["features"], sc["weights"], sc["mean"], sc["std"]))
    return 1.0 / (1.0 + np.exp(-z))


def scaled(p):
    """Bigger working image = finer detail. Pixel-based sizes (blurs, filter sizes) grow with
    the image, so each step means the same thing in real egg size. At 1024 px nothing changes."""
    k = p["work_width"] / 1024
    if k == 1:
        return p
    q = dict(p)
    q["edge_settings"] = [(a, b, c * k) if a != "auto" else (a, b, c * k) for a, b, c in p["edge_settings"]]
    q["grad_blur"] = p["grad_blur"] * k
    q["bg_median"] = int(p.get("bg_median", 51) * k) | 1
    q["canny_blur"] = 1.5 * k
    return q


def prepare(img, p):
    s = p["work_width"] / img.shape[1]
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    flat = flat_field(small, p["sigma_frac"])
    grey = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sat = cv2.cvtColor(flat, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)
    grey_hi = None
    if p.get("small_scale"):
        w2 = min(2 * p["work_width"], max(img.shape[1], p["work_width"]) * 2)
        k = w2 / img.shape[1]
        hi = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        grey_hi = cv2.cvtColor(flat_field(hi, p["sigma_frac"]), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return s, small, flat, grey, sat, grey_hi


def candidates_with_features(img, p):
    p = scaled(p)
    s, small, flat, grey, sat, grey_hi = prepare(img, p)
    med, std = float(np.median(grey)), float(grey.std()) + 1e-6
    gx, gy, mag, gmed = gradient(grey, p["grad_blur"])
    extra = dict(edges=cv2.Canny(cv2.GaussianBlur(grey, (0, 0), p.get("canny_blur", 1.5)).astype(np.uint8), 30, 80), mag=mag, gmed=gmed)
    cands = []
    for c in nms([dict(c, score=c["support"]) for c in candidates(grey, p, grey_hi)], 0.5):
        f = describe(c, grey, sat, med, std, extra)
        if f is not None:
            c["features"] = f
            cands.append(c)
    return s, cands, dict(small=small, flat=flat, grey=grey)


def run(img, p=None, scorer="auto", debug=False):
    """Returns a list of eggs: box + ellipse (ORIGINAL image pixels) + score."""
    p = load_params(p)
    if scorer == "auto":
        scorer = load_scorer() if p["use_scorer"] else None
    s, cands, dbg = candidates_with_features(img, p)
    for c in cands:
        c["score"] = logistic_score(c["features"], scorer) if scorer else c["support"]
    keep = nms([c for c in cands if c["score"] >= p["score_min"]], p["nms_iou"])
    eggs = []
    for c in keep:
        (cx, cy), (d1, d2), ang = c["ellipse"]
        x1, y1, x2, y2 = c["box"]
        eggs.append(dict(box=(x1 / s, y1 / s, x2 / s, y2 / s), score=float(c["score"]),
                         ellipse=((cx / s, cy / s), (d1 / s, d2 / s), ang), features=c["features"]))
    if debug:
        return eggs, dict(dbg, scale=s, candidates=cands, kept=keep)
    return eggs
