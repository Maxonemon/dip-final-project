"""Upgrade 2 for YOLO: train LONGER, with MORE AUGMENTATION and BIGGER IMAGES, on a free Kaggle GPU.
Paste into a Kaggle notebook with the "Helminth Image Dataset" attached, GPU on, internet on.
It rebuilds EXACTLY our split (same image names as data/split.json) and trains 2 models:
  e150_640  : 150 epochs, imgsz 640   (effect of longer training + augmentation)
  e150_1024 : 150 epochs, imgsz 1024  (+ effect of bigger images)
Augmentation (on top of YOLO's defaults: mosaic, left-right flip, HSV colour jitter, scale):
  up-down flip 0.5 and rotation up to 15 degrees: a microscope image has no "up".
"""
import os, sys, shutil, subprocess, xml.etree.ElementTree as ET
SPLIT={'train': '2598 363 7042 8102 371 9845 373 7889 894 4258 7441 1740 6301 5816 377 2093 847 10875 1557 687 996 8911 1377 8500 9227 3108 7672 895 1036 10935 11121 5296 9052 9852 6994 6295 1496 1650 49 9735 881 8930 778 885 4394 6961 1336 3021 11049 6919 1116 6887 9810 9645 2215 1242 4640 9709 7747 9960 9539 1476 3397 1184 45 970 2143 2006 5438 2141 3487 2771 9918 18 9542 1698 7268 344 888 9772 9561 982 832 9133 7235 1305 960 9101 9649 8970 10925 3498 3534 5165 368 2235 47 10839 5076 9012 3007 8005 985 1802 5881 9164 9239 233 9703 9071 1300 1850 5000 2577 33 6645 2084 1655 1540 1394 836 10729 7863 1099 11015 485 10865 10015 9926 1944 9249 1788 8229 702 2061 979 3012 9972 3836 8677 329 8790 10517 2216 103 9206 9942 991 1654 63 4115 9758 8343 5164 10913 6048 8953 9901 10982 8633 5283 9084 5600 1301 9999 10994 4726 7601 1440 9601 830 3480 5188 3814 594 5115 9734 3819 4525 1349 4425 4537 420 10125 9163 2064 4510 5368 924 2088 1125 9134 9648 479 10726 1862 7072 7563 1020 11115 7497 1503 7071 2593 1975 487 6978 2260 7380 9873 8608 972 1701 5455 9296 2557 9962 35 565 9682 9599 9590 378 879 1797 8073 9004 4811 548 2469 3833 152 3769 654 2440 2634 557 2001 5424 8736 8816 11128 3091 5254 1149 9033 7051 1284 6983 364 2073 67 1542 10485 170 1156 5162 2641 9978 483 10304 9053 9078 7966 4819 10385 8004 1358 6146 9256 9121 1265 69 303 9162 3323 9221 10502 841 9113 9495 111 9992 7437 347 8112 938 9954 9825 4951 9337 1095 3331 1425 8852 1857 57 9721', 'val': '9756 2394 6417 835 9716 556 2916 9723 5241 1910 8244 4774 8573 1397 1545 7150 1915 7167 3823 9297 9613 307 952 884 566 480 6113 9827 9733 211 1188 1194 1186 2024 1614 8187 2181 11170 8681 9629 5183 2016 8524 9378 10296 10583 7551 9763 9821 876 2036 9883 2086 708 6573 7023 2202 554 569 5238 7590 915 1581 1429', 'test': '8043 1211 393 9655 2227 1622 2359 6837 8921 0 9031 9277 9694 4235 9722 571 53 7645 386 1770 7082 5170 10921 7682 1321 9100 8920 2178 5161 2789 637 7938 5948 2263 9550 484 9743 630 2130 941 8799 9676 7387 1661 8967 573 9890 10825 1982 898 6985 1414 8366 2934 6123 2087 10183 4402 6323 7027 1762 317 4796 9916 3812'}

R = [r for r, d, f in os.walk("/kaggle/input") if r.endswith("validatedimages")][0]
D = "/kaggle/working/yolo"
for part, names in SPLIT.items():
    os.makedirs(f"{D}/images/{part}", exist_ok=True)
    os.makedirs(f"{D}/labels/{part}", exist_ok=True)
    for n in names.split():
        dst = f"{D}/images/{part}/{n}.jpg"
        if not os.path.exists(dst):
            os.symlink(f"{R}/{n}.jpg", dst)
        lines, x = [], f"{R}/{n}.xml"
        if os.path.exists(x):
            r = ET.parse(x).getroot()
            s = r.find("size")
            W, H = float(s.find("width").text), float(s.find("height").text)
            for o in r.findall("object"):
                b = o.find("bndbox")
                x1, y1, x2, y2 = [float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]
                lines.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        open(f"{D}/labels/{part}/{n}.txt", "w").write("\n".join(lines))
open(f"{D}/egg.yaml", "w").write(f"path: {D}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: egg\n")
print({p: len(os.listdir(f"{D}/images/{p}")) for p in SPLIT})

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)
from ultralytics import YOLO

AUG = dict(flipud=0.5, degrees=15)
for name, size in [("e150_640", 640), ("e150_1024", 1024)]:
    YOLO("yolov8n.pt").train(data=f"{D}/egg.yaml", imgsz=size, epochs=150, batch=16, device=0, seed=0,
                             patience=50, workers=2, project="/kaggle/working/runs", name=name,
                             exist_ok=True, plots=False, **AUG)
    shutil.copy(f"/kaggle/working/runs/{name}/weights/best.pt", f"/kaggle/working/{name}_best.pt")
    print(name, "done")
