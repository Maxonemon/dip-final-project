"""How we score a method. Same code for the classical pipeline and for YOLO.

IoU (Intersection over Union) of two boxes:
    IoU = area of overlap / area of union          (0 = no overlap, 1 = same box)

A detection is a TRUE POSITIVE (TP) if it overlaps a real egg with IoU >= 0.5,
and that real egg was not already taken by a better detection.
Extra detections = FALSE POSITIVES (FP). Missed eggs = FALSE NEGATIVES (FN).

    precision = TP / (TP + FP)      "of what I found, how much is right?"
    recall    = TP / (TP + FN)      "of the real eggs, how many did I find?"
    F1        = 2 * P * R / (P + R) "one number that balances both"

AP (average precision) = area under the precision-recall curve, when we sort the
detections by score. mAP@0.5 = AP with IoU threshold 0.5 (one class: "egg").

Count error per image = |number found - number real|.
Dice of two masks A and B = 2 * |A and B| / (|A| + |B|).
"""
import numpy as np


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match(dets, gts, thr=0.5):
    """Greedy matching, best score first. dets: list of (box, score). gts: list of boxes.
    Returns a list of (score, is_tp) and the number of real eggs."""
    order = sorted(range(len(dets)), key=lambda i: -dets[i][1])
    used = set()
    out = []
    for i in order:
        box, score = dets[i]
        best, bj = 0.0, -1
        for j, g in enumerate(gts):
            if j in used:
                continue
            v = iou(box, g)
            if v > best:
                best, bj = v, j
        if best >= thr:
            used.add(bj)
            out.append((score, True))
        else:
            out.append((score, False))
    return out, len(gts)


def average_precision(scored, n_gt):
    """scored: (score, is_tp) for ALL images together."""
    if n_gt == 0:
        return float("nan")
    s = sorted(scored, key=lambda t: -t[0])
    tp = np.cumsum([t[1] for t in s])
    fp = np.cumsum([not t[1] for t in s])
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1)
    # make precision never go up when recall grows (standard VOC/COCO step)
    prec = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
    r = np.concatenate([[0], rec])
    p = np.concatenate([[prec[0] if len(prec) else 0], prec])
    return float(np.sum((r[1:] - r[:-1]) * p[1:]))


def evaluate(per_image, thr=0.5, score_min=0.0):
    """per_image: list of (dets, gts) with dets=[(box, score)].
    score_min: detections below this score are ignored for P/R/F1 and counting (not for AP)."""
    scored_all, n_gt, tp, fp, fn, count_err = [], 0, 0, 0, 0, []
    for dets, gts in per_image:
        m, n = match(dets, gts, thr)
        scored_all += m
        n_gt += n
        kept = [t for t in m if t[0] >= score_min]
        t_ = sum(1 for t in kept if t[1])
        tp += t_
        fp += len(kept) - t_
        fn += n - t_
        count_err.append(abs(len(kept) - n))
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F1 = 2 * P * R / (P + R) if P + R else 0.0
    return dict(precision=P, recall=R, f1=F1, ap50=average_precision(scored_all, n_gt),
                count_mae=float(np.mean(count_err)) if count_err else 0.0,
                tp=tp, fp=fp, fn=fn, n_gt=n_gt, n_images=len(per_image))


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return 2 * np.logical_and(a, b).sum() / s if s else 1.0
