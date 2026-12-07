"""Train the deep baseline: YOLOv8 nano, one class ("egg").

YOLO = "You Only Look Once": one neural network looks at the whole image once and
outputs boxes + a confidence score for each box.
We start from weights pre-trained on COCO (everyday photos) and fine-tune on our eggs
(this is called transfer learning: the network already knows edges and shapes).

Run:  python scripts/train_yolo.py            (starts, or continues if stopped)
Settings are small on purpose: it trains on a CPU (no GPU).
"""
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "runs" / "yolo_egg"
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 40

last = RUN / "weights" / "last.pt"
if last.exists():
    model = YOLO(str(last))
    model.train(resume=True)
else:
    model = YOLO("yolov8n.pt")
    model.train(data=str(ROOT / "data/yolo/egg.yaml"), epochs=EPOCHS, imgsz=640, batch=8,
                device="cpu", workers=2, seed=0, project=str(RUN.parent), name=RUN.name,
                exist_ok=True, patience=15, plots=True)
