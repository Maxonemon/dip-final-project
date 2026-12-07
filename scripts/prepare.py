"""Prepare the data once: unzip, clean the species names, split, and write YOLO labels.

Run:  python scripts/prepare.py data/helminth_subset.zip

Result:
  data/raw/            the 427 images + XML files
  data/split.json      which image is in train / val / test (fixed seed = same split every time)
  data/yolo/...        the same images with YOLO label files (one class: "egg")
"""
import json
import shutil
import sys
import zipfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load_folder, split  # noqa: E402

# The XML files write the same species in different ways. We merge them.
SPECIES = {
    "ascaris": "ascaris", "trichuris": "trichuris", "hookworm": "hookworm",
    "s.mansoni": "s_mansoni", "taenia": "taenia", "hymenolepis": "hymenolepis",
    "hymenolepis nana": "hymenolepis", "hymenolepsis nana": "hymenolepis",
}


def clean_name(n):
    return SPECIES.get(n.strip().lower(), n.strip().lower())


def main(zip_path):
    raw = ROOT / "data" / "raw"
    if not any(raw.glob("*.jpg")):
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(ROOT / "data")
    samples = load_folder(raw)
    for s in samples:
        for b in s.boxes:
            b.label = clean_name(b.label)
    train, val, test = split(samples, seed=0)
    json.dump({k: [s.image.name for s in v] for k, v in
               dict(train=train, val=val, test=test).items()},
              open(ROOT / "data" / "split.json", "w"), indent=1)

    # YOLO format: one .txt per image, one line per egg: class x_center y_center width height
    # (all divided by the image size, so between 0 and 1). Class 0 = "egg" (any species).
    for name, part in dict(train=train, val=val, test=test).items():
        (ROOT / "data/yolo/images" / name).mkdir(parents=True, exist_ok=True)
        (ROOT / "data/yolo/labels" / name).mkdir(parents=True, exist_ok=True)
        for s in part:
            img = cv2.imread(str(s.image))
            H, W = img.shape[:2]
            dst = ROOT / "data/yolo/images" / name / s.image.name
            if not dst.exists():
                shutil.copy2(s.image, dst)
            lines = [f"0 {(b.x1 + b.x2) / 2 / W:.6f} {(b.y1 + b.y2) / 2 / H:.6f} {b.w / W:.6f} {b.h / H:.6f}"
                     for b in s.boxes]
            (ROOT / "data/yolo/labels" / name / (s.image.stem + ".txt")).write_text("\n".join(lines))
    (ROOT / "data/yolo/egg.yaml").write_text(
        f"path: {(ROOT / 'data/yolo').as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: egg\n")
    n = lambda part: sum(len(s.boxes) for s in part)
    print(f"train {len(train)} images / {n(train)} eggs, val {len(val)} / {n(val)}, test {len(test)} / {n(test)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "helminth_subset.zip")
