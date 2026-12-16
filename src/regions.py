"""Fix (d) - candidates from REGIONS, split with WATERSHED, checked by the same vote.

Plain words:
  1. contrast = |grey - local background| (darker OR lighter than around)
  2. Otsu threshold -> blobs; close small gaps; fill holes
  3. watershed on the distance transform -> cuts two touching eggs apart
  4. each piece -> least-squares ellipse -> SAME size prior + vote as the edge candidates
So watershed is no longer the whole method (that was method A): it only proposes
extra ellipses, and the vote + scorer decide.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from .ellipses import check, gradient


def watershed_labels(grey, p, amin):
    """Steps 1-3: blobs from the contrast threshold, cut apart by watershed.
    Returns the label image (0 = background, 1..n = one piece each) and the blob mask."""
    g8 = np.clip(grey, 0, 255).astype(np.uint8)
    contrast = cv2.absdiff(g8, cv2.medianBlur(g8, p.get("bg_median", 51)))
    contrast = cv2.GaussianBlur(contrast, (0, 0), 2)
    _, m = cv2.threshold(contrast, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    m = ndi.binary_fill_holes(m).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    dist = ndi.distance_transform_edt(m)
    peaks = peak_local_max(dist, min_distance=max(3, int(amin / 2)), labels=m, exclude_border=False)
    markers = np.zeros(m.shape, np.int32)
    for i, (r, c) in enumerate(peaks, 1):
        markers[r, c] = i
    return watershed(-dist, markers, mask=m), m


def region_candidates(grey, p, amin, amax):
    labels, _ = watershed_labels(grey, p, amin)
    grad = gradient(grey, p["grad_blur"])
    out = []
    for lab in range(1, labels.max() + 1):
        ys, xs = np.nonzero(labels == lab)
        if len(xs) < np.pi * (amin / 2) ** 2 * 0.5:     # far too small for the smallest egg
            continue
        x0, y0 = xs.min(), ys.min()
        obj = (labels[y0:ys.max() + 1, x0:xs.max() + 1] == lab).astype(np.uint8)
        cnts, _ = cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=len)
        if len(c) < 5:
            continue
        (cx, cy), axes, ang = cv2.fitEllipse(c)
        cand = check(((cx + x0, cy + y0), axes, ang), grad, p, amin, amax)
        if cand:
            cand["source"] = "regions"
            out.append(cand)
    return out
