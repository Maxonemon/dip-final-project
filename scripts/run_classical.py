"""Run the classical pipeline on one split and score it.

Run:  python scripts/run_classical.py train        (or val / test)
      python scripts/run_classical.py test --set thresh_offset=10 axis_max=0.3
"""
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import pipeline as segment  # noqa: E402
from src.data import read_xml  # noqa: E402
from src.metrics import evaluate  # noqa: E402

PRIOR = ROOT / "results" / "shape_prior.json"


def load_split(name):
    names = json.load(open(ROOT / "data" / "split.json"))[name]
    out = []
    for n in names:
        img = ROOT / "data" / "raw" / n
        xml = img.with_suffix(".xml")
        gts = [(b.x1, b.y1, b.x2, b.y2) for b in read_xml(xml)[2]] if xml.exists() else []
        out.append((img, gts))
    return out


def params(extra=None):
    return segment.load_params(extra)


def run_split(name, extra=None, limit=None):
    p = params(extra)
    per_image = []
    for img_path, gts in load_split(name)[:limit]:
        img = cv2.imread(str(img_path))
        dets = segment.run(img, p)
        per_image.append(([(d["box"], d["score"]) for d in dets], gts))
    return evaluate(per_image), per_image


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    extra = {}
    if "--set" in sys.argv:
        for kv in sys.argv[sys.argv.index("--set") + 1:]:
            k, v = kv.split("=")
            extra[k] = float(v)
    res, _ = run_split(split, extra)
    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in res.items()}, indent=1))
