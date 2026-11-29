"""Convert CRPD (single/double/multi) to detector (YOLO-pose) + recognizer (rectified crops).
CRPD label line: x1 y1 x2 y2 x3 y3 x4 y4 type text   (corners TL,TR,BR,BL; text may be missing)
  python scripts/prepare_crpd.py --root data/crpd --out data/crpd_prep
Rec TSV subset column = "<single|double|multi>_t<type>".
"""
import argparse, os, sys
from multiprocessing import Pool
import cv2
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lpr.common import imread, rectify, PLATE_W, PLATE_H, CHAR2IDX

MARGIN = 0.08


def work(job):
    img_path, lab_path, kind, split, out, name = job
    if not os.path.exists(lab_path):
        return []
    plates = []
    for line in open(lab_path, encoding="utf-8", errors="ignore"):
        t = line.split()
        if len(t) < 9:
            continue
        pts = np.array(list(map(float, t[:8])), np.float32).reshape(4, 2)
        # ~10% of CRPD labels list corners counter-clockwise (TL,BL,BR,TR); normalise to clockwise TL,TR,BR,BL
        # (image coords, y down: clockwise <=> positive cross product of consecutive edges)
        e1, e2 = pts[1] - pts[0], pts[2] - pts[1]
        if e1[0] * e2[1] - e1[1] * e2[0] < 0:
            pts = pts[[0, 3, 2, 1]]
        plates.append((pts, t[8], t[9] if len(t) > 9 else ""))
    if not plates:
        return []
    img = imread(img_path)
    if img is None:
        return []
    H, W = img.shape[:2]
    dimg = os.path.join(out, "det", "images", split, name + ".jpg")
    if not os.path.exists(dimg):
        try:
            os.link(img_path, dimg)
        except OSError:
            cv2.imwrite(dimg, img)
    lines, rows = [], []
    for j, (pts, ptype, text) in enumerate(plates):
        x1, y1 = pts.min(0); x2, y2 = pts.max(0)
        x1, x2 = np.clip([x1, x2], 0, W - 1); y1, y2 = np.clip([y1, y2], 0, H - 1)
        parts = [(x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H]
        for px, py in pts:
            v = 2 if (0 <= px < W and 0 <= py < H) else 0
            parts += [min(max(px / W, 0), 1), min(max(py / H, 0), 1), v]
        lines.append("0 " + " ".join(f"{p:.6f}" if isinstance(p, float) or isinstance(p, np.floating) else str(p) for p in parts))
        if text and 7 <= len(text) <= 8 and all(c in CHAR2IDX for c in text):
            crop = rectify(img, pts, PLATE_W, PLATE_H, MARGIN)
            cname = f"{name}_{j}.png"
            cv2.imwrite(os.path.join(out, "rec", split, cname), crop)
            rows.append(f"{cname}\t{text}\t{kind}_t{ptype}\t{name}.jpg")
    with open(os.path.join(out, "det", "labels", split, name + ".txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/crpd")
    ap.add_argument("--out", default="data/crpd_prep")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    for split in ("train", "val", "test"):
        for d in ("det/images", "det/labels", "rec"):
            os.makedirs(os.path.join(a.out, d, split), exist_ok=True)
        jobs = []
        for kind in ("single", "double", "multi"):
            idir = os.path.join(a.root, f"CRPD_{kind}", split, "images")
            for fn in sorted(os.listdir(idir)):
                stem = os.path.splitext(fn)[0]
                lab = os.path.join(a.root, f"CRPD_{kind}", split, "labels", stem + ".txt")
                name = f"{kind}_{stem}".replace(" ", "_").replace("(", "").replace(")", "")
                jobs.append((os.path.join(idir, fn), lab, kind, split, a.out, name))
        rows = []
        with Pool(a.workers) as pool:
            for r in pool.imap(work, jobs, chunksize=16):
                rows += r
        with open(os.path.join(a.out, "rec", split + ".tsv"), "w", encoding="utf-8") as f:
            f.write("\n".join(rows) + "\n")
        print(split, "images", len(jobs), "rec crops", len(rows), flush=True)
    ydir = os.path.abspath(os.path.join(a.out, "det")).replace("\\", "/")
    with open(os.path.join(a.out, "det", "crpd.yaml"), "w") as f:
        f.write(f"path: {ydir}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                "kpt_shape: [4, 3]\nflip_idx: [1, 0, 3, 2]\nnames:\n  0: plate\n")


if __name__ == "__main__":
    main()
