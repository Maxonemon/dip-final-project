"""YOLO-seg on oval masks. Run in Google Colab (T4 GPU) after uploading data/transfer.zip to /content,
and data/split.json next to this script (or paste SPLIT in).
The dataset has boxes only, so each egg's mask = the oval (ellipse) inside its true box.
Prints SEG_RESULT: validation/test scores with the same rules as src/metrics.py. Result saved in results/yolo_seg.json.
"""
import json
SPLIT = {k: " ".join(n[:-4] if n.endswith(".jpg") else n for n in v) for k, v in json.load(open("split.json")).items()}
import os, sys, time, json, zipfile, subprocess, numpy as np, cv2, xml.etree.ElementTree as ET
f = "/content/transfer.zip"
while not (os.path.exists(f) and os.path.getsize(f) == 248142376):
    time.sleep(5)
if not os.path.exists("/content/data/raw"):
    zipfile.ZipFile(f).extractall("/content")
R, D = "/content/data/raw", "/content/yoloseg"
def gt(n):
    x = f"{R}/{n}.xml"; out = []
    if os.path.exists(x):
        for o in ET.parse(x).getroot().findall("object"):
            b = o.find("bndbox"); out.append([int(round(float(b.find(k).text))) for k in ("xmin", "ymin", "xmax", "ymax")])
    return out
def oval(b, k=32):
    cx, cy, ax, ay = (b[0]+b[2])/2, (b[1]+b[3])/2, (b[2]-b[0])/2, (b[3]-b[1])/2
    t = np.linspace(0, 2*np.pi, k, endpoint=False)
    return np.stack([cx+ax*np.cos(t), cy+ay*np.sin(t)], 1)
for part, names in SPLIT.items():
    os.makedirs(f"{D}/images/{part}", exist_ok=True); os.makedirs(f"{D}/labels/{part}", exist_ok=True)
    for n in names.split():
        dst = f"{D}/images/{part}/{n}.jpg"
        if not os.path.exists(dst): os.symlink(f"{R}/{n}.jpg", dst)
        im = cv2.imread(f"{R}/{n}.jpg"); H, W = im.shape[:2]
        lines = []
        for b in gt(n):
            p = oval(b); p[:, 0] = np.clip(p[:, 0]/W, 0, 1); p[:, 1] = np.clip(p[:, 1]/H, 0, 1)
            lines.append("0 " + " ".join(f"{v:.5f}" for v in p.reshape(-1)))
        open(f"{D}/labels/{part}/{n}.txt", "w").write(chr(10).join(lines))
open(f"{D}/egg.yaml", "w").write(f"path: {D}{chr(10)}train: images/train{chr(10)}val: images/val{chr(10)}test: images/test{chr(10)}names:{chr(10)}  0: egg{chr(10)}")
print({p: len(os.listdir(f"{D}/images/{p}")) for p in SPLIT}, flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)
from ultralytics import YOLO
if not os.path.exists("/content/seg_best.pt"):
    YOLO("yolov8n-seg.pt").train(data=f"{D}/egg.yaml", imgsz=640, epochs=150, batch=16, device=0, seed=0, patience=50, workers=2, project="/content/runs", name="seg640", exist_ok=True, plots=False, flipud=0.5, degrees=15)
    import shutil; shutil.copy("/content/runs/seg640/weights/best.pt", "/content/seg_best.pt")
def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2-x1)*max(0, y2-y1); u = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i
    return i/u if u > 0 else 0.0
def match(dets, gts, thr=0.5):
    used, out = set(), []
    for i in sorted(range(len(dets)), key=lambda i: -dets[i][1]):
        box, s = dets[i]; best, bj = 0.0, -1
        for j, g in enumerate(gts):
            if j not in used and iou(box, g) > best: best, bj = iou(box, g), j
        if best >= thr: used.add(bj); out.append((s, True))
        else: out.append((s, False))
    return out, len(gts)
def ap(sc, n):
    s = sorted(sc, key=lambda t: -t[0]); tp = np.cumsum([t[1] for t in s]); fp = np.cumsum([not t[1] for t in s])
    rec = tp/n; prec = tp/np.maximum(tp+fp, 1); prec = np.maximum.accumulate(prec[::-1])[::-1]
    r = np.concatenate([[0], rec]); p = np.concatenate([[prec[0]], prec])
    return float(np.sum((r[1:]-r[:-1])*p[1:]))
def evaluate(per, smin):
    sa, ng, tp, fp, fn, ce = [], 0, 0, 0, 0, []
    for dets, gts in per:
        m, n = match(dets, gts); sa += m; ng += n; k = [t for t in m if t[0] >= smin]; t_ = sum(1 for t in k if t[1])
        tp += t_; fp += len(k)-t_; fn += n-t_; ce.append(abs(len(k)-n))
    P = tp/(tp+fp) if tp+fp else 0.0; Rr = tp/(tp+fn) if tp+fn else 0.0
    return dict(precision=round(P, 3), recall=round(Rr, 3), f1=round(2*P*Rr/(P+Rr), 3) if P+Rr else 0.0, ap50=round(ap(sa, ng), 3), count_mae=round(float(np.mean(ce)), 3), tp=tp, fp=fp, fn=fn)
m = YOLO("/content/seg_best.pt"); PRED = {}
for sp in ("val", "test"):
    PRED[sp] = []
    for n in SPLIT[sp].split():
        r = m.predict(f"{R}/{n}.jpg", imgsz=640, conf=0.01, max_det=60, retina_masks=True, verbose=False)[0]
        boxes = [[float(v) for v in b] for b in r.boxes.xyxy.cpu().numpy()] if len(r.boxes) else []
        scores = [float(c) for c in r.boxes.conf.cpu().numpy()] if len(r.boxes) else []
        masks = r.masks.data.cpu().numpy() > 0.5 if r.masks is not None else []
        PRED[sp].append((n, list(zip(boxes, scores)), masks, gt(n)))
thr = max(np.arange(0.05, 0.96, 0.05), key=lambda t: evaluate([(d, g) for _, d, _, g in PRED["val"]], t)["f1"])
val = evaluate([(d, g) for _, d, _, g in PRED["val"]], thr); test = evaluate([(d, g) for _, d, _, g in PRED["test"]], thr)
vals = []
for n, dets, masks, gts in PRED["test"]:
    if not gts: continue
    H, W = cv2.imread(f"{R}/{n}.jpg").shape[:2]
    for g in gts:
        cands = [(iou(b, g), i) for i, (b, s) in enumerate(dets) if s >= thr]
        best = max(cands, default=(0, -1))
        if best[0] < 0.5: vals.append(0.0); continue
        t = np.zeros((H, W), np.uint8); cv2.ellipse(t, (((g[0]+g[2])/2, (g[1]+g[3])/2), (g[2]-g[0], g[3]-g[1]), 0), 1, -1)
        pm = masks[best[1]]
        if pm.shape != t.shape: pm = cv2.resize(pm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        a, b = pm.astype(bool), t.astype(bool); vals.append(float(2*np.logical_and(a, b).sum()/(a.sum()+b.sum())))
v = np.array(vals); fo = v[v > 0]
res = dict(threshold=round(float(thr), 2), val=val, test=test, dice_all=round(float(v.mean()), 3), dice_found=round(float(fo.mean()), 3), found=int(len(fo)), eggs=int(len(v)))
print("SEG_RESULT " + json.dumps(res), flush=True)
