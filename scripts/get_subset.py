"""Download a small part of the Kaggle Helminth dataset (not the full 26.6 GB).

It downloads image N.jpg and its label N.xml into data/raw/.
N is spread over the whole dataset (0, 14, 28, ... up to about 11,000),
because nearby numbers often come from the same slide and the same microscope.
Spreading them gives us many slides, species and microscopes.
Images with no egg have no .xml: that is normal.

Needs: pip install -U kaggle   and your Kaggle API token saved as C:\\Users\\<you>\\.kaggle\\access_token
(Kaggle website > Settings > API > Create New Token).

Run:  python scripts/get_subset.py 800
"""
import sys
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

DATASET = "oliverjackhiggins/helminth-image-dataset"
FOLDER = "helminthfinaldataset/validatedimages"

count = int(sys.argv[1]) if len(sys.argv) > 1 else 800
out = Path(__file__).resolve().parent.parent / "data" / "raw"
out.mkdir(parents=True, exist_ok=True)

api = KaggleApi()
api.authenticate()

step = max(1, 11000 // count)
numbers = list(range(0, 11000, step))[:count]

for i, n in enumerate(numbers):
    for ext in ("jpg", "xml"):
        name = f"{n}.{ext}"
        if (out / name).exists():
            continue
        try:
            api.dataset_download_file(DATASET, f"{FOLDER}/{name}", path=str(out), quiet=True)
        except Exception:
            pass  # missing .xml = image with no egg
    if i % 50 == 0:
        print(f"{i}/{count} done")

# Kaggle sometimes saves files zipped: unzip them.
import zipfile
for z in out.glob("*.zip"):
    with zipfile.ZipFile(z) as f:
        f.extractall(out)
    z.unlink()
print("Finished:", len(list(out.glob("*.jpg"))), "images,", len(list(out.glob("*.xml"))), "label files")
