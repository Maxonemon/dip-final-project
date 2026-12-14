"""BASELINE (method A): threshold + watershed + ellipse rules. Kept to show WHY we needed edges + voting.

Steps (each one is a function below, so you can show and explain it alone):
  1. flat_field      -> even out the light            (src/flatfield.py)
  2. to_darkness     -> one grey channel where eggs are bright
  3. threshold       -> Otsu: split egg-like pixels from background
  4. clean           -> morphology: close gaps, fill holes, remove specks
  5. split           -> watershed: cut touching objects apart
  6. fit + describe  -> fit an ellipse to each object, measure its shape
  7. shape prior     -> keep only objects that look like an egg of the right size

All parameters live in one dictionary (PARAMS) so you can change them live in the demo.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from skimage.feature import peak_local_max

from .flatfield import flat_field

PARAMS = dict(
    work_width=1024,      # we shrink every image to this width first (speed + same scale for all)
    sigma_frac=0.08,      # flat-field blur size (fraction of width)
    blur=2.0,             # small blur before threshold, removes pixel noise
    contrast=0,           # 0 = "darker than background", 1 = "different from the local background" (darker OR lighter)
    thresh_offset=0,      # added to the Otsu threshold: + = stricter, - = looser
    close_px=5,           # closing radius: joins broken egg shells
    min_area_frac=2e-4,   # objects smaller than this (fraction of image area) are noise
    ws_min_dist=0.6,      # watershed: min distance between two centres, as a fraction of min egg radius
    # shape prior (filled from the training data by learn_prior)
    axis_min=0.0, axis_max=1.0,   # major axis length, as a fraction of image width
    ratio_max=2.6,        # major / minor: eggs are ovals, not long sticks
    solidity_min=0.85,    # area / convex hull area: eggs have no big holes in their outline
    fit_min=0.75,         # overlap between the object and its fitted ellipse (IoU)
)


def to_contrast(img, mode, median=51):
    """mode 0: 255 - grey (dark things become bright).
    mode 1: |grey - local background|, local background = median filter 51 px.
    Mode 1 also finds eggs that are LIGHTER than the background."""
    if mode == 0:
        return to_darkness(img)
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bg = cv2.medianBlur(grey, median)
    return cv2.absdiff(grey, bg)


def to_darkness(img):
    """Eggs are darker and more brown than the background.
    We use 255 - grey, so eggs become BRIGHT (easier to think about)."""
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return 255 - grey


def threshold(dark, p):
    """Otsu picks the threshold that best separates two groups of pixel values
    (it maximises the variance BETWEEN the two groups)."""
    d = cv2.GaussianBlur(dark, (0, 0), p["blur"])
    t, _ = cv2.threshold(d, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = np.clip(t + p["thresh_offset"], 0, 255)
    return (d > t).astype(np.uint8), t


def clean(mask, p):
    """Closing = dilate then erode: joins small gaps in the egg shell.
    Fill holes: the inside of an egg can be light, we want a full blob.
    Remove small objects: dust and bacteria are much smaller than eggs."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * p["close_px"] + 1,) * 2)
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    m = ndi.binary_fill_holes(m).astype(np.uint8)
    o = 2 * p.get("open_px", 2) + 1
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (o, o)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    min_area = p["min_area_frac"] * m.size
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lab].astype(np.uint8)


def split(mask, p):
    """Watershed on the distance transform.
    Distance transform: each pixel = distance to the nearest background pixel.
    The centre of each egg is a 'peak'. Water rises from each peak; where two
    lakes meet, we build a dam = the cut between two touching eggs."""
    dist = ndi.distance_transform_edt(mask)
    min_r = max(3, int(p["axis_min"] * mask.shape[1] / 4))        # about half the smallest minor axis
    peaks = peak_local_max(dist, min_distance=max(3, int(p["ws_min_dist"] * min_r)),
                           labels=mask, exclude_border=False)
    markers = np.zeros(mask.shape, np.int32)
    for i, (r, c) in enumerate(peaks, 1):
        markers[r, c] = i
    return watershed(-dist, markers, mask=mask)


def describe(labels):
    """For each object: fit an ellipse and measure its shape.
    (Each object is processed inside its own small window, not the whole image: same result, much faster.)"""
    out = []
    H, W = labels.shape
    for lab, sl in enumerate(ndi.find_objects(labels), 1):
        if sl is None:
            continue
        y0, x0 = sl[0].start, sl[1].start
        obj_small = (labels[sl] == lab).astype(np.uint8)
        cnts, _ = cv2.findContours(obj_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea) + np.array([[x0, y0]])
        if len(c) < 5:                      # an ellipse needs at least 5 points
            continue
        area = cv2.contourArea(c)
        hull = cv2.contourArea(cv2.convexHull(c))
        (cx, cy), (d1, d2), ang = cv2.fitEllipse(c)   # least-squares ellipse (Fitzgibbon)
        major, minor = max(d1, d2), max(min(d1, d2), 1e-6)
        # window that holds both the object and its ellipse
        ex, ey, ew, eh = cv2.boundingRect(cv2.boxPoints(((cx, cy), (d1, d2), ang)).astype(np.int32))
        wx0, wy0 = max(0, min(ex, x0) - 2), max(0, min(ey, y0) - 2)
        wx1, wy1 = min(W, max(ex + ew, sl[1].stop) + 2), min(H, max(ey + eh, sl[0].stop) + 2)
        obj = (labels[wy0:wy1, wx0:wx1] == lab)
        ell = np.zeros(obj.shape, np.uint8)
        cv2.ellipse(ell, ((cx - wx0, cy - wy0), (d1, d2), ang), 1, -1)
        inter = np.logical_and(ell, obj).sum()
        union = np.logical_or(ell, obj).sum()
        out.append(dict(cx=cx, cy=cy, major=major, minor=minor, angle=ang, ellipse=((cx, cy), (d1, d2), ang),
                        area=area, solidity=area / hull if hull else 0, ratio=major / minor,
                        fit=inter / union if union else 0, contour=c))
    return out


def shape_prior(objs, width, p):
    """Keep objects that look like an egg: right size, oval, smooth outline, ellipse-shaped."""
    keep = []
    for o in objs:
        a = o["major"] / width
        o["ok_size"] = p["axis_min"] <= a <= p["axis_max"]
        o["ok_shape"] = o["ratio"] <= p["ratio_max"] and o["solidity"] >= p["solidity_min"] and o["fit"] >= p["fit_min"]
        if o["ok_size"] and o["ok_shape"]:
            keep.append(o)
    return keep


def run(img, p=None, debug=False):
    """Full pipeline on one BGR image. Returns detections in ORIGINAL image pixels."""
    p = {**PARAMS, **(p or {})}
    s = p["work_width"] / img.shape[1]
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ff = flat_field(small, p["sigma_frac"])
    k = p["work_width"] / 1024                       # bigger image: pixel sizes grow with it
    p = dict(p, blur=p["blur"] * k, close_px=int(round(p["close_px"] * k)), open_px=int(round(2 * k)))
    dark = to_contrast(ff, int(p["contrast"]), int(51 * k) | 1)
    mask, t = threshold(dark, p)
    mask = clean(mask, p)
    labels = split(mask, p)
    objs = describe(labels)
    eggs = shape_prior(objs, small.shape[1], p)
    dets = []
    for o in eggs:
        x, y, w, h = cv2.boundingRect(cv2.ellipse2Poly((int(o["cx"]), int(o["cy"])),
                                                       (int(o["major"] / 2), int(o["minor"] / 2)),
                                                       int(o["angle"] - 90 if o["ellipse"][1][0] < o["ellipse"][1][1] else o["angle"]),
                                                       0, 360, 5))
        score = o["fit"] * o["solidity"]
        dets.append(dict(box=(x / s, y / s, (x + w) / s, (y + h) / s), score=float(score),
                         ellipse=((o["cx"] / s, o["cy"] / s), (o["ellipse"][1][0] / s, o["ellipse"][1][1] / s), o["angle"])))
    if debug:
        return dets, dict(small=small, flat=ff, dark=dark, thresh=t, mask=mask, labels=labels, objs=objs, eggs=eggs)
    return dets
