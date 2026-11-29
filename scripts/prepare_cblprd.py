"""Write recognizer TSVs for CBLPRD-330k (already-cropped plates; images are read in place).
  python scripts/prepare_cblprd.py --root data/cblprd --out data/cblprd_rec
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lpr.common import CHAR2IDX

TYPE_EN = {"普通蓝牌": "blue", "单层黄牌": "yellow_single", "双层黄牌": "yellow_double", "新能源小型车": "green_small",
           "新能源大型车": "green_large", "拖拉机绿牌": "tractor", "黑色车牌": "black"}

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/cblprd")
ap.add_argument("--out", default="data/cblprd_rec")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
root = os.path.abspath(a.root).replace("\\", "/")
for split in ("train", "val"):
    rows, skipped = [], 0
    for line in open(os.path.join(a.root, split + ".txt"), encoding="utf-8"):
        t = line.split()
        if len(t) < 3 or not all(c in CHAR2IDX for c in t[1]) or not 7 <= len(t[1]) <= 8:
            skipped += 1
            continue
        rows.append(f"{root}/{t[0]}\t{t[1]}\t{TYPE_EN.get(t[2], t[2])}")
    open(os.path.join(a.out, split + ".tsv"), "w", encoding="utf-8").write("\n".join(rows) + "\n")
    print(split, len(rows), "skipped", skipped)
