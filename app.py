"""DEMO APP: go through the final exam photos and see how each method does.

Run (inside the project folder, venv active):
    python -m streamlit run app.py
It opens in your browser. Everything runs on your laptop (CPU).

Top:    the same photo, 3 methods side by side, with right / false alarms / missed.
Bottom: my oval method step by step, with the watershed part.
White dashed boxes = the true eggs.
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from src import baseline_watershed, pipeline
from src.ellipses import edges_and_gradient
from src.metrics import iou
from src.regions import watershed_labels

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
GREEN, ORANGE, BLUE, WHITE = (0, 200, 0), (0, 140, 255), (255, 80, 0), (255, 255, 255)
YOLO_W = ROOT / "runs/yolo_egg_gpu/weights/best.pt"           # 150 epochs on GPU
if not YOLO_W.exists():
    YOLO_W = ROOT / "runs/yolo_egg/weights/best.pt"           # 30 epochs on CPU
YOLO_CONF = 0.4                                               # chosen on the practice exam
A_SCORE = json.load(open(ROOT / "results/val_thresholds.json"))["A"]

st.set_page_config(page_title="Worm egg demo", layout="wide")


# ---------- data and methods (results are kept, so going back is instant) ------
@st.cache_data
def true_boxes():
    out = {}
    with open(ROOT / "data/all_labels.csv") as f:
        for r in csv.DictReader(f):
            if r["xmin"]:
                out.setdefault(r["image"], []).append(
                    [float(r["xmin"]), float(r["ymin"]), float(r["xmax"]), float(r["ymax"])])
    return out


@st.cache_resource
def yolo():
    from ultralytics import YOLO
    return YOLO(str(YOLO_W))


@st.cache_data
def run_A(name):
    p = dict(baseline_watershed.PARAMS, **json.load(open(ROOT / "results/shape_prior.json")))
    p.update(json.load(open(ROOT / "results/tuning_A.json"))["best"]["setting"])
    return [d for d in baseline_watershed.run(cv2.imread(str(RAW / name)), p) if d["score"] >= A_SCORE]


@st.cache_data
def run_C(name):
    return pipeline.run(cv2.imread(str(RAW / name)), debug=True)


@st.cache_data
def run_Y(name):
    r = yolo().predict(cv2.imread(str(RAW / name)), imgsz=640, verbose=False, device="cpu")[0]
    return [b for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()) if c >= YOLO_CONF]


def grade(boxes, truth):
    """Right = overlaps a true egg by at least half (IoU >= 0.5), one box per egg."""
    used, ok = set(), 0
    for g in truth:
        best = max(((iou(b, g), i) for i, b in enumerate(boxes) if i not in used), default=(0, -1))
        if best[0] >= 0.5:
            used.add(best[1])
            ok += 1
    return ok, len(boxes) - ok, len(truth) - ok


def ell(e, k=1.0):
    (cx, cy), (d1, d2), a = e
    return (cx * k, cy * k), (d1 * k, d2 * k), a


def dashed(img, boxes, t):
    for x1, y1, x2, y2 in [map(int, b) for b in boxes]:
        for x in range(x1, x2, 4 * t):
            cv2.line(img, (x, y1), (min(x + 2 * t, x2), y1), WHITE, t)
            cv2.line(img, (x, y2), (min(x + 2 * t, x2), y2), WHITE, t)
        for y in range(y1, y2, 4 * t):
            cv2.line(img, (x1, y), (x1, min(y + 2 * t, y2)), WHITE, t)
            cv2.line(img, (x2, y), (x2, min(y + 2 * t, y2)), WHITE, t)
    return img


def show(where, img, caption=None):
    """Picture as wide as its column (works on old and new Streamlit)."""
    try:
        where.image(img, caption=caption, width="stretch")
    except TypeError:
        where.image(img, caption=caption, use_container_width=True)


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------- pick a photo --------------------------------------------------------
photos = json.load(open(ROOT / "data/split.json"))["test"]
truths = true_boxes()
if "i" not in st.session_state:
    st.session_state.i = 0

st.sidebar.title("Worm egg demo")
st.sidebar.caption("Final exam: 65 photos the methods never saw before.")
b1, b2 = st.sidebar.columns(2)
if b1.button("◀ Previous"):
    st.session_state.i = (st.session_state.i - 1) % len(photos)
if b2.button("Next ▶"):
    st.session_state.i = (st.session_state.i + 1) % len(photos)
name = st.sidebar.selectbox("Photo", photos, index=st.session_state.i)
st.session_state.i = photos.index(name)
st.sidebar.markdown(f"Photo **{st.session_state.i + 1}** of {len(photos)}")
truth = truths.get(name, [])
st.sidebar.markdown(f"True eggs in this photo: **{len(truth)}**")
st.sidebar.caption("White dashed box = a true egg.\nRight = overlaps a true egg by at least half (IoU ≥ 0.5).")

img = cv2.imread(str(RAW / name))
t = max(2, img.shape[1] // 300)

# ---------- 3 methods side by side ------------------------------------------------
st.markdown(f"## {name}")
with st.spinner("Running the 3 methods..."):
    A = run_A(name)
    eggs, dbg = run_C(name)
    Y = run_Y(name)

cols = st.columns(3)
for col, title, colour, boxes, draw in [
    (cols[0], "Simple rules (threshold + watershed)", ORANGE, [d["box"] for d in A],
     lambda im: [cv2.ellipse(im, ell(d["ellipse"]), ORANGE, t) for d in A]),
    (cols[1], "My oval method", GREEN, [g["box"] for g in eggs],
     lambda im: [cv2.ellipse(im, ell(g["ellipse"]), GREEN, t) for g in eggs]),
    (cols[2], "YOLO (150 epochs, GPU)", BLUE, Y,
     lambda im: [cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), BLUE, t) for b in Y]),
]:
    im = dashed(img.copy(), truth, t)
    draw(im)
    ok, fa, miss = grade(boxes, truth)
    col.markdown(f"#### {title}")
    show(col, rgb(im))
    col.markdown(f"✅ **{ok}** right &nbsp;&nbsp; ❌ **{fa}** false alarm(s) &nbsp;&nbsp; ⚪ **{miss}** missed")

# ---------- my method, step by step -------------------------------------------------
st.markdown("---")
st.markdown("## My oval method, step by step")
p = pipeline.scaled(pipeline.load_params())
small, grey = dbg["small"], dbg["grey"]
k = dbg["scale"]                                   # original photo -> working size (1024 px wide)

lo, hi, blur = p["edge_settings"][0]
edges, *_ = edges_and_gradient(grey, lo, hi, blur, p["grad_blur"])

labels, blobs = watershed_labels(grey, p, p["axis_min"] * grey.shape[1])
rng = np.random.default_rng(0)
colours = rng.integers(60, 255, (labels.max() + 1, 3), dtype=np.uint8)
colours[0] = 0
pieces = colours[labels]
ws = cv2.addWeighted(small, 0.45, pieces, 0.55, 0)
ws[labels == 0] = (small[labels == 0] * 0.45).astype(np.uint8)
cuts = cv2.morphologyEx(labels.astype(np.uint16), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
ws[cuts & (blobs > 0)] = (255, 255, 255)           # white lines = the watershed cuts

cand = small.copy()
for c in dbg["candidates"]:
    cv2.ellipse(cand, c["ellipse"], ORANGE if c.get("source") == "regions" else BLUE, 2)
n_ws = sum(c.get("source") == "regions" for c in dbg["candidates"])

final = dashed(small.copy(), [[v * k for v in b] for b in truth], 2)
for c in dbg["kept"]:
    cv2.ellipse(final, c["ellipse"], GREEN, 3)
    x1, y1 = int(c["box"][0]), int(c["box"][1])
    cv2.putText(final, f"{c['score']:.2f}", (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2)

r1 = st.columns(3)
show(r1[0], rgb(dbg["flat"]), caption="1. Flat-field: the light is now even")
show(r1[1], edges, caption="2a. Canny: the borders (white)")
show(r1[2], rgb(ws), caption="2b. Watershed: blobs that stand out, cut into pieces (white lines = cuts)")
r2 = st.columns(3)
show(r2[0], rgb(cand), caption=f"3-4. Ovals with an egg's size that pass the vote: {len(dbg['candidates'])} "
            f"(blue = from borders, orange = from watershed: {n_ws})")
show(r2[1], rgb(final), caption=f"5. Score ≥ {p['score_min']}: {len(dbg['kept'])} egg(s), with their score")
r2[2].markdown(
    "**How to read it**\n\n"
    "1. Even the light.\n"
    "2. Find egg candidates two ways: **Canny** borders, and **watershed** pieces.\n"
    "3. Fit an oval on each one.\n"
    "4. Keep ovals with an egg's size whose border passes the **90-point vote**.\n"
    "5. The **score** (9 numbers per oval) decides: egg or not.")
