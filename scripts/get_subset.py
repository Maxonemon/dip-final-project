"""Download a small part of the Kaggle Helminth dataset (not the full 26.6 GB).

It downloads image N.jpg and its label N.xml, for N = 0 .. COUNT-1, into data/raw/.
Images with no egg have no .xml: that is normal.

Needs: pip install kaggle   and your Kaggle API token in C:\\Users\\<you>\\.kaggle\\kaggle.json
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

for n in range(count):
    for ext in ("jpg", "xml"):
        name = f"{n}.{ext}"
        if (out / name).exists():
            continue
        try:
            api.dataset_download_file(DATASET, f"{FOLDER}/{name}", path=str(out), quiet=True)
        except Exception:
            pass  # missing .xml = image with no egg
    if n % 50 == 0:
        print(f"{n}/{count} done")

# Kaggle sometimes saves files zipped: unzip them.
import zipfile
for z in out.glob("*.zip"):
    with zipfile.ZipFile(z) as f:
        f.extractall(out)
    z.unlink()
print("Finished:", len(list(out.glob("*.jpg"))), "images,", len(list(out.glob("*.xml"))), "label files")
