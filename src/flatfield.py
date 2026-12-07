"""Step 1 - Flat-field correction (make the light even).

What it does, in plain words:
  The microscope lamp is brighter in the centre than at the edges.
  So the same egg looks darker at the edge than in the centre.
  We estimate this smooth "light pattern" and divide it out.

Formula (for each pixel p):
  corrected(p) = image(p) / background(p) * mean(background)

How we get the background:
  A very big blur. The eggs are small, so a big blur removes them
  and keeps only the slow change of light across the image.

Parameter you can change live:
  sigma = how big the blur is, as a fraction of the image width.
  Too small -> the blur keeps the eggs -> the eggs are erased.
  Too big   -> the blur cannot follow the light -> the edges stay dark.
"""
import cv2
import numpy as np


def flat_field(img, sigma_frac=0.08):
    """img: colour image (H, W, 3), uint8. Returns the corrected image, uint8."""
    f = img.astype(np.float32) + 1.0               # +1 so we never divide by 0
    sigma = sigma_frac * img.shape[1]
    # Blur a small copy (much faster), then resize back: the light changes slowly anyway.
    small = cv2.resize(f, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg = cv2.GaussianBlur(small, (0, 0), sigma * 0.25)
    bg = cv2.resize(bg, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    out = f / bg * bg.mean(axis=(0, 1))            # divide, then bring back to normal brightness
    return np.clip(out, 0, 255).astype(np.uint8)
