"""Step 5 - Shape and intensity descriptors for each ellipse candidate.

For each candidate we cut 3 zones with the ellipse itself:
  inside = ellipse shrunk to 70%     (the egg content)
  rim    = between 70% and 100%      (the shell)
  ring   = between 100% and 140%     (the background just around the egg)

Then 9 numbers. All brightness values are divided by the image's standard
deviation, so a dark image and a bright image give comparable numbers.
"""
import cv2
import numpy as np

FEATURES = [
    "support",     # Hough vote: fraction of the border with a well-aligned edge
    "strength",    # how strong those edges are (compared to the image's median edge)
    "log_size",    # log(long axis / image width)
    "ratio",       # long axis / short axis (1 = circle)
    "in_vs_out",   # inside brightness - ring brightness
    "in_texture",  # how much the inside varies (std)
    "in_vs_img",   # inside brightness - median brightness of the whole image
    "rim_vs_in",   # rim brightness - inside brightness (dark shell -> negative)
    "sat_vs_out",  # inside colour saturation - ring saturation (eggs are often more yellow/brown)
]
# fix (c): two TEXTURE numbers. A bubble is empty inside, an egg has some structure,
# dirt is very busy inside.
TEXTURE = [
    "in_edges",    # fraction of the inside that is Canny edge pixels
    "in_grad",     # mean gradient strength inside (divided by the image's median gradient)
]
ALL_FEATURES = FEATURES + TEXTURE


def describe(cand, grey, sat, img_median, img_std, extra=None):
    (cx, cy), (d1, d2), ang = cand["ellipse"]
    H, W = grey.shape
    R = max(d1, d2) * 0.75
    x0, y0 = int(max(0, cx - R)), int(max(0, cy - R))
    x1, y1 = int(min(W, cx + R + 1)), int(min(H, cy + R + 1))
    if x1 - x0 < 5 or y1 - y0 < 5:
        return None

    def zone(f):
        k = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.ellipse(k, ((cx - x0, cy - y0), (d1 * f, d2 * f), ang), 1, -1)
        return k.astype(bool)

    inside, full, big = zone(0.7), zone(1.0), zone(1.4)
    rim, ring = full & ~inside, big & ~full
    if inside.sum() < 5 or ring.sum() < 5 or rim.sum() < 5:
        return None
    G, S = grey[y0:y1, x0:x1], sat[y0:y1, x0:x1]
    tex = {}
    if extra is not None:
        tex = dict(in_edges=float((extra["edges"][y0:y1, x0:x1][inside] > 0).mean()),
                   in_grad=float(extra["mag"][y0:y1, x0:x1][inside].mean()) / extra["gmed"])
    return dict(**tex,
        support=cand["support"],
        strength=cand["strength"],
        log_size=float(np.log(max(d1, d2) / W)),
        ratio=max(d1, d2) / max(min(d1, d2), 1e-6),
        in_vs_out=float(G[inside].mean() - G[ring].mean()) / img_std,
        in_texture=float(G[inside].std()) / img_std,
        in_vs_img=float(G[inside].mean() - img_median) / img_std,
        rim_vs_in=float(G[rim].mean() - G[inside].mean()) / img_std,
        sat_vs_out=float(S[inside].mean() - S[ring].mean()) / 64.0,
    )
