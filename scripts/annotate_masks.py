"""MY OWN DATA: trace the exact outline of test eggs by hand (for the Dice score).

The dataset only gives boxes. Dice needs the true egg shape, so I draw it myself.

Run on my PC:   python scripts/annotate_masks.py            (continues where I stopped)

Controls (in the window):
  left click   = add a point on the egg outline (go around the egg, 10-20 points)
  right click  = remove the last point
  ENTER/SPACE  = this egg is done, next egg
  s            = skip this egg (cannot see it well)
  q            = save and quit
The outlines are saved in data/masks.json after every egg.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.run_classical import load_split  # noqa: E402

OUT = ROOT / "data" / "masks.json"
MAX_EGGS = 50
DISPLAY = 600


def main():
    done = json.load(open(OUT)) if OUT.exists() else {}
    eggs = []
    for img_path, gts in load_split("test"):
        for i, g in enumerate(gts):
            eggs.append((img_path, i, g))
    eggs = eggs[:MAX_EGGS]
    todo = [e for e in eggs if f"{e[0].name}#{e[1]}" not in done]
    print(f"{len(eggs) - len(todo)} done, {len(todo)} to do")
    for img_path, i, (x1, y1, x2, y2) in todo:
        key = f"{img_path.name}#{i}"
        img = cv2.imread(str(img_path))
        pad = int(0.4 * max(x2 - x1, y2 - y1))
        cx0, cy0 = max(0, x1 - pad), max(0, y1 - pad)
        crop = img[cy0:min(img.shape[0], y2 + pad), cx0:min(img.shape[1], x2 + pad)]
        k = DISPLAY / max(crop.shape[:2])
        view = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        pts = []

        def click(ev, x, y, *_):
            if ev == cv2.EVENT_LBUTTONDOWN:
                pts.append((x, y))
            elif ev == cv2.EVENT_RBUTTONDOWN and pts:
                pts.pop()

        cv2.namedWindow("trace the egg outline")
        cv2.setMouseCallback("trace the egg outline", click)
        while True:
            v = view.copy()
            cv2.putText(v, f"{key}  points: {len(pts)}  ENTER=done s=skip q=quit", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
            if len(pts) > 1:
                cv2.polylines(v, [np.array(pts)], len(pts) > 2, (0, 255, 0), 2)
            for p in pts:
                cv2.circle(v, p, 3, (0, 0, 255), -1)
            cv2.imshow("trace the egg outline", v)
            c = cv2.waitKey(30) & 0xFF
            if c in (13, 32) and len(pts) >= 5:
                # back to ORIGINAL image pixels
                done[key] = [[cx0 + x / k, cy0 + y / k] for x, y in pts]
                break
            if c == ord("s"):
                done[key] = None
                break
            if c == ord("q"):
                json.dump(done, open(OUT, "w"), indent=1)
                cv2.destroyAllWindows()
                print(f"saved {sum(v is not None for v in done.values())} outlines")
                return
        json.dump(done, open(OUT, "w"), indent=1)
    cv2.destroyAllWindows()
    print(f"finished: {sum(v is not None for v in done.values())} outlines in {OUT}")


if __name__ == "__main__":
    main()
