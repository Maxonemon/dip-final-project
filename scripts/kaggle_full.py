"""My oval method (C2) on the FULL Helminth dataset (about 11,000 images), on Kaggle.

Run in a Kaggle notebook with the "Helminth Image Dataset" added as input,
with src/ and this script copied next to each other (about 30-60 min on 4 CPU cores).
Result of my run: results/full_dataset.json

Same method, same code (src/), same steps as on the 427 images:
  1. split all images 70 / 15 / 15 (train / validation / test), seed 0.
     The 65 old test images are always put in the test set, so I can compare.
  2. size prior   = 2% and 98% percentiles of the egg long side / width (train boxes only)
  3. candidates   = steps 1-4 of the pipeline, on every image (all CPU cores in parallel)
  4. scorer       = logistic regression on the train candidates (label: IoU >= 0.5 with a true box)
  5. threshold    = best F1 on validation
  6. test         = precision, recall, F1, mAP@0.5, count error
"""
import glob
import json
import os
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "src").exists() else HERE      # repo: scripts/ ; Kaggle: code/
sys.path.insert(0, str(ROOT))
from src import pipeline  # noqa: E402
from src.data import read_xml  # noqa: E402
from src.descriptors import FEATURES  # noqa: E402
from src.ellipses import nms  # noqa: E402
from src.metrics import evaluate, iou  # noqa: E402

OUT = Path(os.environ.get("OUT", "/kaggle/working"))
_old = ROOT / "data" / "split.json"
OLD_TEST = json.load(open(_old))["test"] if _old.exists() else json.load(open(HERE / "old_test.json"))

# ---------- 1. find the images and split them ----------
jpgs = sorted(glob.glob(os.environ.get("IN", "/kaggle/input") + "/**/validatedimages/*.jpg", recursive=True))
if not jpgs:
    jpgs = sorted(glob.glob("/kaggle/input/**/*.jpg", recursive=True))
by_name = {}
for j in jpgs:
    by_name.setdefault(os.path.basename(j), j)          # one copy of each image
names = sorted(by_name)
print(f"{len(names)} images found", flush=True)


def truth(name):
    xml = Path(by_name[name]).with_suffix(".xml")
    if not xml.exists():
        return []
    return [(b.x1, b.y1, b.x2, b.y2) for b in read_xml(xml)[2]]


rest = [n for n in names if n not in set(OLD_TEST)]
random.Random(0).shuffle(rest)
n = len(names)
a, b = int(0.70 * n), int(0.70 * n) + int(0.15 * n)
split = dict(train=rest[:a], val=rest[a:b], test=rest[b:] + [t for t in OLD_TEST if t in by_name])
json.dump(split, open(OUT / "split_full.json", "w"))
print({k: len(v) for k, v in split.items()}, flush=True)
GT = {nm: truth(nm) for nm in names}

# ---------- 2. size prior from the train boxes ----------
rel = []
for nm in split["train"]:
    if GT[nm]:
        W = read_xml(Path(by_name[nm]).with_suffix(".xml"))[0] or cv2.imread(by_name[nm]).shape[1]
        rel += [max(g[2] - g[0], g[3] - g[1]) / W for g in GT[nm]]
prior = dict(axis_min=float(np.percentile(rel, 2)), axis_max=float(np.percentile(rel, 98)))
print(f"{len(rel)} train eggs, size prior {prior}", flush=True)

# same settings as the final method on 427 images (C2)
P = pipeline.load_params(dict(prior, score_min=0.0, regions=True, small_scale=False, texture=False,
                              edge_settings=[[30, 80, 1.5], [15, 40, 1.5], [30, 80, 3.0], ["auto", 90, 1.5]]))


# ---------- 3. candidates on every image ----------
def one(nm):
    img = cv2.imread(by_name[nm])
    if img is None:
        return nm, []
    s, cands, _ = pipeline.candidates_with_features(img, P)
    return nm, [dict(box=[v / s for v in c["box"]], f=[c["features"][k] for k in FEATURES]) for c in cands]


cache = OUT / "candidates.jsonl"
done = {}
if cache.exists():
    for line in open(cache):
        d = json.loads(line)
        done[d["n"]] = d["c"]
todo = [nm for nm in names if nm not in done]
print(f"candidates: {len(done)} done, {len(todo)} to do, {os.cpu_count()} cores", flush=True)
t0 = time.time()
with open(cache, "a") as f, Pool(os.cpu_count()) as pool:
    for i, (nm, c) in enumerate(pool.imap_unordered(one, todo, chunksize=4), 1):
        done[nm] = c
        f.write(json.dumps(dict(n=nm, c=c)) + "\n")
        if i % 250 == 0:
            el = time.time() - t0
            print(f"  {i}/{len(todo)}  {el / 60:.0f} min, about {el / i * (len(todo) - i) / 60:.0f} min left", flush=True)

# ---------- 4. scorer on train ----------
X, y = [], []
for nm in split["train"]:
    for c in done[nm]:
        X.append(c["f"])
        y.append(int(any(iou(c["box"], g) >= 0.5 for g in GT[nm])))
X, y = np.array(X), np.array(y)
n_gt = sum(len(GT[nm]) for nm in split["train"])
print(f"train: {len(y)} candidates, {y.sum()} real eggs, candidate recall {y.sum() / n_gt:.2f}", flush=True)
mean, std = X.mean(0), X.std(0) + 1e-9
clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit((X - mean) / std, y)


def scored(nm):
    if not done[nm]:
        return []
    s = clf.predict_proba((np.array([c["f"] for c in done[nm]]) - mean) / std)[:, 1]
    return [dict(box=c["box"], score=float(v)) for c, v in zip(done[nm], s)]


def run(names_, thr):
    per = []
    for nm in names_:
        kept = nms([c for c in scored(nm) if c["score"] >= thr], P["nms_iou"])
        per.append(([(c["box"], c["score"]) for c in kept], GT[nm]))
    return evaluate(per)


# ---------- 5. threshold on validation ----------
best = max(((round(float(t), 2), run(split["val"], t)) for t in np.arange(0.05, 0.96, 0.05)),
           key=lambda r: r[1]["f1"])
print(f"best threshold on validation: {best[0]}  F1 {best[1]['f1']:.3f}", flush=True)

# ---------- 6. test ----------
res = dict(images=len(names), split={k: len(v) for k, v in split.items()}, prior=prior, threshold=best[0],
           val=best[1], test_all=run(split["test"], best[0]),
           test_old_65=run([t for t in OLD_TEST if t in by_name], best[0]),
           train_candidates=int(len(y)), train_candidate_recall=float(y.sum() / n_gt))
json.dump(res, open(OUT / "full_results.json", "w"), indent=1, default=float)
for k in ("val", "test_all", "test_old_65"):
    r = res[k]
    print(f"{k:12s} P {r['precision']:.3f}  R {r['recall']:.3f}  F1 {r['f1']:.3f}  mAP {r['ap50']:.3f}  count {r['count_mae']:.2f}")
