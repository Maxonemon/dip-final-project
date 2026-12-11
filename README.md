# Helminth egg segmentation in Kato-Katz smears

DIP final project #8 (DAUST).
**Question:** can shape priors (ellipses of known size) make classical segmentation competitive with a deep detector (YOLO)?
**Short answer (test set, 65 images, 105 eggs):** no. The shape prior takes the classical method from F1 0.15 (tuned threshold + watershed) to 0.39, but YOLOv8n reaches F1 0.82.
Full explanation of every step: `docs/EXPLAINED.md`.

## Results (test images, after the fair-tuning round)

| Method | Precision | Recall | F1 | mAP@0.5 | Count error (eggs/image) | Seconds/image |
|---|---|---|---|---|---|---|
| A: threshold + watershed (tuned) | 0.17 | 0.13 | 0.15 | 0.08 | 1.25 | 0.23 |
| B: edge ellipses + vote + size prior | 0.24 | 0.35 | 0.29 | 0.18 | 1.77 | 0.18 |
| C1: B + descriptors + scorer | 0.46 | 0.33 | 0.39 | 0.22 | 1.00 | 0.18 |
| C2 (final): C1 + adaptive edges + watershed regions | 0.46 | 0.34 | 0.39 | 0.22 | 0.97 | 1.18 |
| C2 without size prior | 0.43 | 0.34 | 0.38 | 0.22 | 1.02 | 2.34 |
| YOLOv8n (deep) | 0.88 | 0.77 | 0.82 | 0.87 | 0.51 | 0.47 |

Test set: 65 images, 105 eggs. A detection counts if IoU >= 0.5.

First test run (before tuning A and adding C2) is kept in `results/v1/`.

## Setup (Windows, once)

```
cd C:\Users\abdou\Documents\cv\dip-final-project
pip install -r requirements.txt scikit-learn
python scripts\prepare.py            # needs data\raw\ (the 427 images) -> split + YOLO labels
```

## Live demo

```
python scripts\demo.py data\raw\1622.jpg --yolo
python scripts\demo.py NEW_IMAGE.jpg --set support_min=0.75 score_min=0.6
```
Picture saved in `results\demo\`.

## Reproduce everything

```
python scripts\learn_prior.py        # size prior from training boxes   -> results\shape_prior.json
python scripts\tune.py A             # fair grid search for method A    -> results\tuning_A.json
python scripts\evaluate.py --val-threshold A   # A's score threshold on val
python scripts\ablate_C.py           # try the C fixes one by one (val)  -> results\ablation_C.json
python scripts\train_scorer.py       # logistic scorer + threshold (val) -> results\scorer.json
python scripts\train_yolo.py 30      # YOLOv8n, CPU, ~1 hour            -> runs\yolo_egg\weights\best.pt
python scripts\yolo_threshold.py     # YOLO confidence threshold (val)   -> results\yolo_threshold.json
python scripts\evaluate.py           # all methods on the test images    -> results\test_table.md
python scripts\annotate_masks.py     # MY OWN DATA: trace egg outlines   -> data\masks.json
python scripts\dice.py               # Dice on my traced outlines        -> results\dice.json
python scripts\show_failures.py C 7082.jpg 2359.jpg    # failure pictures -> results\failures\
```

## Data

Kaggle "Helminth Image Dataset" (O. Higgins, University of Glasgow, thesis DOI 10.5525/gla.thesis.83947).
Subset of 427 images made with my Kaggle notebook (https://www.kaggle.com/code/maguettesall/notebook38f1ccfc29).
Split with a fixed seed: train 298 / val 64 / test 65 images.
