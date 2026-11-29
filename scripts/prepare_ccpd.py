"""Build detector (YOLO-pose) and recognizer (rectified crops) datasets from CCPD using the
Laroca et al. "CCPD-Fair" split (de-duplicated train/val/test).

Usage:
  python scripts/prepare_ccpd.py --root data --out data/ccpd_prep --max-train 40000 --max-val 4000
Outputs:
  out/det/{images,labels}/{train,val,test}   (hard links + YOLO-pose labels; cls 0, 4 corners TL,TR,BR,BL)
  out/rec/{split}/NNNNNNNN.png + out/rec/{split}.tsv   (name \t text \t subset \t tilt \t horizon)
  out/det/ccpd.yaml
"""
import argparse, os, random, sys
from multiprocessing import Pool
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lpr.common import parse_ccpd_name, rectify, imread, PLATE_W, PLATE_H

MARGIN = 0.08
SPLIT_MAP = {"training": "train", "validation": "val", "testing": "test"}


def resolve(root, rel):
    sub = rel.split("/")[0]
    base = "ccpd2020/CCPD2020" if sub == "ccpd_green" else "ccpd2019/CCPD2019"
    return os.path.join(root, base, rel)


def work(args):
    idx, path, rel, split, out = args
    info = parse_ccpd_name(path)
    if info is None or not os.path.exists(path):
        return None
    img = imread(path)
    if img is None:
        return None
    H, W = img.shape[:2]
    subset = rel.split("/")[0]
    name = f"{idx:08d}"
    # detector sample: hard link image, write label
    dimg = os.path.join(out, "det", "images", split, name + ".jpg")
    try:
        os.link(path, dimg)
    except OSError:
        cv2.imwrite(dimg, img)
    x1, y1, x2, y2 = info["bbox"]
    k = info["corners"]
    parts = [0, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H]
    for (px, py) in k:
        parts += [px / W, py / H, 2]
    with open(os.path.join(out, "det", "labels", split, name + ".txt"), "w") as f:
        f.write(" ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in parts) + "\n")
    # recognizer sample
    crop = rectify(img, k, PLATE_W, PLATE_H, MARGIN)
    cv2.imwrite(os.path.join(out, "rec", split, name + ".png"), crop)
    return f"{name}.png\t{info['text']}\t{subset}\t{info['vertical']}\t{info['horizon']}\t{name}.jpg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default="data/ccpd_prep")
    ap.add_argument("--splits", default="data/splits/splits/CCPD-Fair.txt")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--max-test", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    items = {"train": [], "val": [], "test": []}
    for line in open(a.splits, encoding="utf-8"):
        rel, tag = line.strip().split(";")
        if tag in SPLIT_MAP:
            items[SPLIT_MAP[tag]].append(rel)
    rng = random.Random(a.seed)
    caps = {"train": a.max_train, "val": a.max_val, "test": a.max_test}
    for s in items:
        rng.shuffle(items[s])
        if caps[s]:
            items[s] = items[s][: caps[s]]
        print(s, len(items[s]))

    for s in items:
        for d in ("det/images", "det/labels", "rec"):
            os.makedirs(os.path.join(a.out, d, s), exist_ok=True)

    with Pool(a.workers) as pool:
        for s, rels in items.items():
            jobs = [(i, resolve(a.root, r), r, s, a.out) for i, r in enumerate(rels)]
            rows = []
            for n, r in enumerate(pool.imap(work, jobs, chunksize=64)):
                if r:
                    rows.append(r)
                if n % 5000 == 0:
                    print(s, n, flush=True)
            with open(os.path.join(a.out, "rec", s + ".tsv"), "w", encoding="utf-8") as f:
                f.write("\n".join(rows) + "\n")
            print(s, "done", len(rows))

    ydir = os.path.abspath(os.path.join(a.out, "det")).replace("\\", "/")
    with open(os.path.join(a.out, "det", "ccpd.yaml"), "w") as f:
        f.write(f"path: {ydir}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                "kpt_shape: [4, 3]\nflip_idx: [1, 0, 3, 2]\nnames:\n  0: plate\n")


if __name__ == "__main__":
    main()
