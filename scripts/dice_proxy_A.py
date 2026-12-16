"""Dice proxy for method A (simple rules: threshold + watershed).

Same rules as scripts/dice_proxy.py: truth = ellipse inside the true box,
A's mask = ellipse inside A's box (A keeps one ellipse per region), missed egg = 0.
Run: python scripts/dice_proxy_A.py  -> results/dice_proxy_A.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from dice_proxy import R, run, yolo_getter  # noqa: E402

thr = json.load(open(R / "val_thresholds.json"))["A"]
out = run({"A simple rules (ellipse in box)": yolo_getter("per_image_A.json", thr)})
json.dump(out, open(R / "dice_proxy_A.json", "w"), indent=1)
