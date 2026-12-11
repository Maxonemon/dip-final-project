"""Steps 2-4 - Find ellipse candidates from edges, and check them by voting.

Plain words:
  2. EDGES:   Canny finds thin lines where brightness changes fast (the egg shell).
  3. FIT:     every connected piece of edge (a "chain") gets an ellipse fitted to it.
              Even a broken arc of a shell gives a good ellipse.
  4. VOTE:    we walk around the fitted ellipse (90 points). At each point we ask:
              "is there a strong edge here, AND does it point straight out from the
              ellipse (like the spoke of a wheel)?" support = fraction of YES answers.
              This is the idea of the Hough transform: edge pixels vote for a shape.
              Random texture points in all directions, so it gets low support.

The SIZE PRIOR is applied here: an ellipse whose long axis is outside
[axis_min, axis_max] (fraction of image width, learned from training eggs) is dropped.
"""
import cv2
import numpy as np

from .metrics import iou


def edges_and_gradient(grey, canny_lo, canny_hi, blur, grad_blur):
    """grey: float32 image. Returns Canny edges and the gradient (gx, gy, magnitude)."""
    e = cv2.Canny(cv2.GaussianBlur(grey, (0, 0), blur).astype(np.uint8), canny_lo, canny_hi)
    gs = cv2.GaussianBlur(grey, (0, 0), grad_blur)
    gx = cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=3)     # change of brightness left -> right
    gy = cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=3)     # change of brightness top -> bottom
    mag = np.hypot(gx, gy) + 1e-6                      # strength = sqrt(gx^2 + gy^2)
    return e, gx, gy, mag


def ellipse_points(cx, cy, d1, d2, angle, n=90):
    """n points on the ellipse border + the outward normal (unit vector) at each point."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    a, b, th = d1 / 2, d2 / 2, np.deg2rad(angle)
    px, py = a * np.cos(t), b * np.sin(t)
    X = cx + px * np.cos(th) - py * np.sin(th)
    Y = cy + px * np.sin(th) + py * np.cos(th)
    nx, ny = np.cos(t) / a, np.sin(t) / b               # normal of x^2/a^2 + y^2/b^2 = 1
    NX = nx * np.cos(th) - ny * np.sin(th)
    NY = nx * np.sin(th) + ny * np.cos(th)
    nn = np.hypot(NX, NY)
    return X, Y, NX / nn, NY / nn


def vote(gx, gy, mag, ell, align, grad_min):
    """Hough-style check of one ellipse. Returns (support, strength) or None."""
    (cx, cy), (d1, d2), ang = ell
    H, W = mag.shape
    X, Y, NX, NY = ellipse_points(cx, cy, d1, d2, ang)
    ok = (X >= 0) & (X < W - 1) & (Y >= 0) & (Y < H - 1)
    if ok.sum() < 45:                                   # more than half the ellipse is outside the image
        return None
    xi, yi = X[ok].astype(int), Y[ok].astype(int)
    # cos of the angle between the gradient and the normal: 1 = points straight out
    cos = np.abs(gx[yi, xi] * NX[ok] + gy[yi, xi] * NY[ok]) / mag[yi, xi]
    yes = (cos >= align) & (mag[yi, xi] >= grad_min)
    support = float(yes.mean())
    strength = float(np.mean(mag[yi, xi] * cos))
    box = cv2.boundingRect(np.stack([X[ok], Y[ok]], 1).astype(np.int32))
    return support, strength, box


def auto_thresholds(grey, blur, pct):
    """Adaptive Canny thresholds (fix a): high = the pct-th percentile of this image's
    gradient strength, low = 0.4 * high. A faint image gets lower thresholds by itself."""
    b = cv2.GaussianBlur(grey, (0, 0), blur).astype(np.uint8)
    gx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    hi = float(np.percentile(np.abs(gx) + np.abs(gy), pct))   # Canny uses |gx| + |gy| by default
    hi = max(hi, 10.0)
    return 0.4 * hi, hi


def check(ell, grad, p, amin, amax):
    """Size + shape prior, then the vote. Returns a candidate dict or None."""
    gx, gy, mag, med = grad
    (cx, cy), (d1, d2), ang = ell
    major, minor = max(d1, d2), min(d1, d2)
    if not (amin <= major <= amax) or minor < 1 or major / minor > p["ratio_max"]:
        return None                                      # SIZE + SHAPE PRIOR
    v = vote(gx, gy, mag, ell, p["align"], p["grad_min"])
    if v is None or v[0] < p["support_min"]:
        return None
    support, strength, (x, y, w, h) = v
    return dict(ellipse=ell, box=(x, y, x + w, y + h), support=support, strength=strength / med)


def gradient(grey, blur):
    gs = cv2.GaussianBlur(grey, (0, 0), blur)
    gx = cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy) + 1e-6
    return gx, gy, mag, float(np.median(mag)) + 1e-6


def edge_candidates(grey, p, amin, amax, settings, source):
    out = []
    for setting in settings:
        if setting[0] == "auto":                         # ("auto", percentile, blur)
            _, pct, blur = setting
            lo, hi = auto_thresholds(grey, blur, pct)
        else:
            lo, hi, blur = setting
        e = cv2.Canny(cv2.GaussianBlur(grey, (0, 0), blur).astype(np.uint8), lo, hi)
        grad = gradient(grey, max(blur, p["grad_blur"]))
        chains, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        min_len = np.pi * amin * p["min_arc"]          # a chain must cover part of the smallest egg
        for c in chains:
            if len(c) / 2 < min_len or len(c) < 10:      # findContours walks each chain twice
                continue
            cand = check(cv2.fitEllipse(c), grad, p, amin, amax)   # least-squares fit (Fitzgibbon 1999)
            if cand:
                cand["source"] = source
                out.append(cand)
    return out


def candidates(grey, p, grey_hi=None):
    """All ellipse candidates for one image (in work-image pixels).
    1. edges with a few Canny settings (normal, faint, smooth [, adaptive])
    2. optional (fix b): the same on a 2x bigger image, only for SMALL ellipses
    3. optional (fix d): regions from threshold + watershed (src/regions.py)
    The scorer removes the wrong ones later."""
    H, W = grey.shape
    amin, amax = p["axis_min"] * W, p["axis_max"] * W
    out = edge_candidates(grey, p, amin, amax, p["edge_settings"], "edges")
    if p.get("small_scale") and grey_hi is not None:
        k = grey_hi.shape[1] / W
        small_max = p["small_axis_max"] * W
        for c in edge_candidates(grey_hi, p, amin * k, small_max * k, p["edge_settings"][:2], "small"):
            (cx, cy), (d1, d2), ang = c["ellipse"]
            c["ellipse"] = ((cx / k, cy / k), (d1 / k, d2 / k), ang)
            c["box"] = tuple(v / k for v in c["box"])
            out.append(c)
    if p.get("regions"):
        from .regions import region_candidates
        out += region_candidates(grey, p, amin, amax)
    return out


def nms(dets, thr, key="score"):
    """Non-maximum suppression: when two candidates overlap (IoU > thr), keep the better one."""
    keep = []
    for d in sorted(dets, key=lambda d: -d[key]):
        if all(iou(d["box"], k["box"]) <= thr for k in keep):
            keep.append(d)
    return keep
