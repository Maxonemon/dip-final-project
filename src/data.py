"""Read the dataset: images + Pascal VOC XML boxes.

Each image "123.jpg" has a label file "123.xml".
The XML lists every egg as a box: species name + (xmin, ymin, xmax, ymax) in pixels.
Some images have no XML: they contain no egg (empty background).
"""
from dataclasses import dataclass, field
from pathlib import Path
import xml.etree.ElementTree as ET
import random


@dataclass
class Box:
    label: str          # species name, as written in the XML
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def w(self):
        return self.x2 - self.x1

    @property
    def h(self):
        return self.y2 - self.y1


@dataclass
class Sample:
    image: Path
    width: int = 0
    height: int = 0
    boxes: list = field(default_factory=list)


def read_xml(path):
    """Return (width, height, list of Box) from one VOC XML file."""
    root = ET.parse(path).getroot()
    size = root.find("size")
    w = int(float(size.find("width").text)) if size is not None else 0
    h = int(float(size.find("height").text)) if size is not None else 0
    boxes = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (int(round(float(bb.find(k).text))) for k in ("xmin", "ymin", "xmax", "ymax"))
        boxes.append(Box(name, x1, y1, x2, y2))
    return w, h, boxes


def load_folder(folder):
    """List every image in the folder with its boxes (empty list if no XML)."""
    folder = Path(folder)
    samples = []
    for img in sorted(folder.glob("*.jpg"), key=lambda p: (len(p.stem), p.stem)):
        s = Sample(img)
        xml = img.with_suffix(".xml")
        if xml.exists():
            s.width, s.height, s.boxes = read_xml(xml)
        samples.append(s)
    return samples


def split(samples, seed=0, frac=(0.7, 0.15, 0.15)):
    """Shuffle once with a fixed seed, then cut into train / val / test.

    Fixed seed = the split is the same every time we run the code
    (so the numbers in the paper can be reproduced).
    """
    s = list(samples)
    random.Random(seed).shuffle(s)
    n = len(s)
    a = int(frac[0] * n)
    b = a + int(frac[1] * n)
    return s[:a], s[a:b], s[b:]
