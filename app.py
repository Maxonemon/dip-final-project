"""DEMO APP: pick a photo, pick the methods, move the settings, see the eggs.

Run (inside the project folder, venv active):
    pip install streamlit
    streamlit run app.py
It opens in your browser. Everything runs on your laptop (CPU).

Colours on the photo:
    green ovals   = my oval method (C)
    orange ovals  = simple rules (A: threshold + watershed)
    blue boxes    = YOLO
    white dashed  = the true eggs (only for photos from the dataset)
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

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
GREEN, ORANGE, BLUE, WHITE = (0, 200, 0), (0, 140, 255), (255, 80, 0), (255, 255, 255)
YOLO_MODELS = {
    "YOLO: 150 epochs on GPU": ROOT / "runs/yolo_egg_gpu/weights/best.pt",
    "YOLO: 30 epochs on my laptop CPU": ROOT / "runs/yolo_egg/weights/best.pt",
}

st.set_page_config(page_title="Worm egg demo", layout="wide")


# ---------- data -------------------------------------------------------------
@st.cache_data
def true_boxes():
    out = {}
    with open(ROOT / "data/all_labels.csv") as f:
        for r in csv.DictReader(f):
            if r["xmin"]:
                out.setdefault(r["image"], []).append(
                    [float(r["xmin"]), float(r["ymin"]), float(r["xmax"]), float(r["ymax"])])
    return out


@st.cache_data
def test_photos():
    return json.load(open(ROOT / "data/split.json"))["test"]


@st.cache_resource
def load_yolo(path):
    from ultralytics import YOLO
    return YOLO(str(path))


def params_A():
    """Same setting as in the experiments (scripts/evaluate.py)."""
    p = dict(baseline_watershed.PARAMS, **json.load(open(ROOT / "results/shape_prior.json")))
    p.update(json.load(open(ROOT / "results/tuning_A.json"))["best"]["setting"])
    return p


def hits(boxes, truth):
    """How many true eggs have a found box with IoU >= 0.5 (one box per egg)."""
    used, n = set(), 0
    for g in truth:
        best = max(((iou(b, g), i) for i, b in enumerate(boxes) if i not in used), default=(0, -1))
        if best[0] >= 0.5:
            used.add(best[1])
            n += 1
    return n


# ---------- sidebar: photo, methods, settings ----------------------------------
st.sidebar.title("Worm egg demo")
src = st.sidebar.radio("Photo", ["From my final exam (test set)", "Upload a new photo"])
name, img = None, None
if src.startswith("From"):
    name = st.sidebar.selectbox("Test photo", test_photos())
    img = cv2.imread(str(RAW / name))
else:
    up = st.sidebar.file_uploader("Photo (jpg / png)", type=["jpg", "jpeg", "png"])
    if up is not None:
        img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
        name = up.name

st.sidebar.markdown("### Methods")
use_A = st.sidebar.checkbox("Simple rules (orange)", value=False)
use_C = st.sidebar.checkbox("My oval method (green)", value=True)
use_Y = st.sidebar.checkbox("YOLO (blue)", value=True)
show_truth = st.sidebar.checkbox("Show true eggs (white)", value=True)

base = pipeline.load_params()
if use_C:
    with st.sidebar.expander("My oval method: settings", expanded=True):
        score_min = st.slider("Score limit (step 5)", 0.0, 1.0, float(base["score_min"]), 0.05,
                              help="Lower = more eggs, more false alarms")
        support_min = st.slider("Vote: share of YES points (step 4)", 0.2, 0.9, float(base["support_min"]), 0.05,
                                help="Share of the 90 border points that must sit on a real edge")
        axis = st.slider("Egg size: long side, share of photo width (step 4)", 0.0, 0.5,
                         (float(base["axis_min"]), float(base["axis_max"])), 0.005,
                         help="The shape prior: smaller or bigger ovals are thrown away")
        ratio_max = st.slider("Max long / short side (step 4)", 1.0, 4.0, float(base["ratio_max"]), 0.1)
        regions = st.checkbox("Also use watershed candidates (step 2)", value=bool(base["regions"]))
if use_A:
    pA = params_A()
    with st.sidebar.expander("Simple rules: settings", expanded=True):
        thr_A = st.slider("Score limit", 0.0, 1.0, 0.8, 0.05, help="Score = how well the oval fits the blob")
        offset_A = st.slider("Threshold shift (+ = stricter)", -40, 40, int(pA["thresh_offset"]), 5)
        close_A = st.slider("Close gaps (pixels)", 0, 15, int(pA["close_px"]), 1)
if use_Y:
    with st.sidebar.expander("YOLO: settings", expanded=True):
        models = [k for k, v in YOLO_MODELS.items() if v.exists()]
        if not models:
            st.error("No YOLO weights found in runs/")
            use_Y = False
        else:
            model_name = st.selectbox("Model", models)
            conf_Y = st.slider("Confidence limit", 0.05, 0.95, 0.4, 0.05,
                               help="Lower = more eggs, more false alarms")

# ---------- run ---------------------------------------------------------------
if img is None:
    st.info("Pick or upload a photo on the left.")
    st.stop()

truth = true_boxes().get(name, []) if src.startswith("From") else []
drawn = img.copy()
t = max(2, img.shape[1] // 400)          # line thickness grows with the photo
rows, debug = [], None

if use_A:
    with st.spinner("Simple rules..."):
        dets = baseline_watershed.run(img, dict(pA, thresh_offset=offset_A, close_px=close_A))
        dets = [d for d in dets if d["score"] >= thr_A]
    for d in dets:
        cv2.ellipse(drawn, tuple(map(tuple, d["ellipse"][:2])) + (d["ellipse"][2],), ORANGE, t)
    rows.append(("Simple rules", len(dets), [d["box"] for d in dets]))

if use_C:
    with st.spinner("My oval method..."):
        extra = dict(score_min=score_min, support_min=support_min, axis_min=axis[0], axis_max=axis[1],
                     ratio_max=ratio_max, regions=regions)
        eggs, debug = pipeline.run(img, extra, debug=True)
    for g in eggs:
        cv2.ellipse(drawn, tuple(map(tuple, g["ellipse"][:2])) + (g["ellipse"][2],), GREEN, t)
        x1, y1 = int(g["box"][0]), int(g["box"][1])
        cv2.putText(drawn, f"{g['score']:.2f}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, t / 3, GREEN, t)
    rows.append(("My oval method", len(eggs), [g["box"] for g in eggs]))

if use_Y:
    with st.spinner("YOLO..."):
        r = load_yolo(YOLO_MODELS[model_name]).predict(img, imgsz=640, verbose=False, device="cpu")[0]
    boxes = [b for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()) if c >= conf_Y]
    for b in boxes:
        cv2.rectangle(drawn, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), BLUE, t)
    rows.append(("YOLO", len(boxes), boxes))

if show_truth:
    for g in truth:                       # dashed white box
        x1, y1, x2, y2 = map(int, g)
        for x in range(x1, x2, 20):
            cv2.line(drawn, (x, y1), (min(x + 10, x2), y1), WHITE, t)
            cv2.line(drawn, (x, y2), (min(x + 10, x2), y2), WHITE, t)
        for y in range(y1, y2, 20):
            cv2.line(drawn, (x1, y), (x1, min(y + 10, y2)), WHITE, t)
            cv2.line(drawn, (x2, y), (x2, min(y + 10, y2)), WHITE, t)

# ---------- show ----------------------------------------------------------------
left, right = st.columns([3, 1])
try:                                      # newer Streamlit
    left.image(cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB), caption=name, width="stretch")
except TypeError:                         # older Streamlit
    left.image(cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB), caption=name, use_container_width=True)
with right:
    st.markdown(f"### Eggs found")
    if truth:
        st.markdown(f"True eggs in this photo: **{len(truth)}**")
    for label, n, boxes in rows:
        line = f"**{label}**: {n}"
        if truth:
            ok = hits(boxes, truth)
            line += f" — {ok} right, {n - ok} false alarm(s), {len(truth) - ok} missed"
        st.markdown(line)
    if truth:
        st.caption("Right = overlaps a true egg by at least half (IoU ≥ 0.5).")

if use_C and debug is not None:
    with st.expander("Show the 5 steps of my oval method"):
        p = pipeline.load_params(extra)
        lo, hi, blur = p["edge_settings"][0]
        e, *_ = edges_and_gradient(debug["grey"], lo, hi, blur, p["grad_blur"])
        small = debug["small"]
        cand = small.copy()
        for c in debug["candidates"]:     # red = few YES votes, green = many
            cv2.ellipse(cand, c["ellipse"], (0, int(255 * c["support"]), int(255 * (1 - c["support"]))), 2)
        kept = small.copy()
        for c in debug["kept"]:
            cv2.ellipse(kept, c["ellipse"], GREEN, 3)
        c1, c2, c3, c4 = st.columns(4)
        c1.image(cv2.cvtColor(debug["flat"], cv2.COLOR_BGR2RGB), caption="1. Flat-field (even light)")
        c2.image(e, caption="2. Canny edges")
        c3.image(cv2.cvtColor(cand, cv2.COLOR_BGR2RGB), caption=f"3–4. {len(debug['candidates'])} ovals (colour = vote)")
        c4.image(cv2.cvtColor(kept, cv2.COLOR_BGR2RGB), caption=f"5. Kept by the score: {len(debug['kept'])}")
