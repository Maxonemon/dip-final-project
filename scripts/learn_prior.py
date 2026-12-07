"""Learn the SIZE part of the shape prior from the training boxes only.

The prior = "an egg's long side is between axis_min and axis_max of the image width".
We take the 2nd and 98th percentile of (long side of box / image width) over all
training eggs. Percentiles (not min/max) so that one strange box does not decide.

We use ONLY the training split: the test images must stay unseen.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import read_xml  # noqa: E402

names = json.load(open(ROOT / "data" / "split.json"))["train"]
rel, ratio = [], []
for n in names:
    xml = (ROOT / "data" / "raw" / n).with_suffix(".xml")
    if not xml.exists():
        continue
    W, H, boxes = read_xml(xml)
    for b in boxes:
        rel.append(max(b.w, b.h) / W)
        ratio.append(max(b.w, b.h) / max(min(b.w, b.h), 1))
rel, ratio = np.array(rel), np.array(ratio)
prior = dict(axis_min=float(np.percentile(rel, 2)), axis_max=float(np.percentile(rel, 98)))
print(f"{len(rel)} training eggs")
print(f"long side / width: 2% = {prior['axis_min']:.3f}, median = {np.median(rel):.3f}, 98% = {prior['axis_max']:.3f}")
print(f"box long/short ratio: median {np.median(ratio):.2f}, 98% {np.percentile(ratio, 98):.2f}")
(ROOT / "results").mkdir(exist_ok=True)
json.dump(prior, open(ROOT / "results" / "shape_prior.json", "w"), indent=1)
