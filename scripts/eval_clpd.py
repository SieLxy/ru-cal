"""External test on CLPD (Zhang et al. 2020, 1200 real images, 31 provinces; https://github.com/wangpengnorman/CLPD_dataset).
No CLPD image is used for training or selection: models and the detector threshold are the frozen ones from CCPD/CRPD dev.

CLPD.csv rows: image path, x1,y1 (TL), x2,y2 (TR), x3,y3 (BR), x4,y4 (BL), label   (label is GBK-encoded on Windows).
Two protocols are reported (an image counts as correct only when the whole string matches):
  rec_gt   recognition only: crop rectified with the annotated 4 corners (comparable to recognition-only papers)
  e2e      detector top-1 box (highest confidence); correct if its AABB IoU with the annotated plate > 0.6 (and > 0.7)
           and its text equals the label. Images with no detection count as errors.
Labels containing characters outside our charset or shorter than 7 characters (occluded plates) are kept and counted
as errors; they are also reported separately so the "supported-label" accuracy can be quoted.

  python scripts/eval_clpd.py --root data/CLPD --rec outputs/rec/structlpr/struct_strong/best.pt \
      --out outputs/eval/clpd/clpd_struct_strong.json
"""
import argparse, csv, glob, io, json, os, sys, time
from collections import Counter
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lpr.common import imread, rectify, PLATE_W, PLATE_H, CHAR2IDX
from lpr.detectors import load_detector
from lpr.models import StructLPR, LPRNetCTC, CTC_KINDS, build_recognizer, MAX_LEN

MARGIN = 0.08


def load_rec(path, dev):
    ck = torch.load(path, map_location=dev)
    kind = ck["args"]["model"]
    m = build_recognizer(kind)
    m.load_state_dict(ck["model"]); m.to(dev).eval()
    return m, kind


def read_csv(root):
    """-> list of (image_path, corners 4x2 float32, label). Tries GBK first (official encoding), then UTF-8."""
    cands = glob.glob(os.path.join(root, "**", "CLPD.csv"), recursive=True) or glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)
    if not cands:
        sys.exit(f"no CLPD.csv under {root}")
    raw = open(cands[0], "rb").read()
    for enc in ("gbk", "utf-8-sig", "utf-8"):
        try:
            text = raw.decode(enc); break
        except UnicodeDecodeError:
            continue
    else:
        sys.exit("cannot decode CLPD.csv")
    base = os.path.dirname(cands[0])
    rows = []
    for r in csv.reader(io.StringIO(text)):
        if len(r) < 10:
            continue
        try:
            pts = np.float32([float(v) for v in r[1:9]]).reshape(4, 2)
        except ValueError:
            continue  # header
        rel = r[0].strip().replace("\\", "/")
        path = next((p for p in (os.path.join(base, rel), os.path.join(root, rel),
                                 os.path.join(base, os.path.basename(rel))) if os.path.exists(p)), None)
        rows.append((path, pts, r[9].strip()))
    return rows, cands[0], enc


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def recognize(rec, kind, crops, dev):
    x = torch.from_numpy(np.stack(crops)[:, :, :, ::-1].copy()).permute(0, 3, 1, 2).float()
    x = x.div_(255).sub_(0.5).div_(0.5).to(dev)
    with torch.no_grad():
        out = rec(x)
    return StructLPR.decode(out[0].float()) if kind not in CTC_KINDS else LPRNetCTC.decode(out.float())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/CLPD")
    ap.add_argument("--det", default="runs/det/det_main/weights/best.pt")
    ap.add_argument("--rec", required=True)
    ap.add_argument("--rectify", default="kpt", choices=["kpt", "box"], help="e2e crop: detector corners or AABB")
    ap.add_argument("--conf", type=float, default=0.3, help="frozen threshold selected on CCPD/CRPD dev (never on CLPD)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.out and os.path.exists(a.out):
        sys.exit(f"{a.out} exists: refusing to overwrite")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows, csv_path, enc = read_csv(a.root)
    rec, kind = load_rec(a.rec, dev)
    det = load_detector(a.det)
    C = Counter(); per_image = []; t0 = time.time()
    for path, pts, label in rows:
        supported = 7 <= len(label) <= MAX_LEN and all(c in CHAR2IDX for c in label)
        C["images"] += 1; C["supported"] += supported
        if path is None:
            C["missing_file"] += 1; per_image.append((None, label, None, None, 0, 0, 0)); continue
        img = imread(path)
        gt_box = (*pts.min(0), *pts.max(0))
        t_gt = recognize(rec, kind, [rectify(img, pts, PLATE_W, PLATE_H, MARGIN)], dev)[0]
        ok_gt = int(t_gt == label)
        boxes, kps, confs = det.predict(img, imgsz=a.imgsz, conf=a.conf)
        t_e2e, i_top = None, 0.0
        if len(boxes):
            k = int(np.argmax(confs)); b = boxes[k]
            corners = kps[k] if (a.rectify == "kpt" and kps is not None) else np.float32(
                [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]])
            t_e2e = recognize(rec, kind, [rectify(img, corners, PLATE_W, PLATE_H, MARGIN)], dev)[0]
            i_top = iou(b, gt_box)
        ok6 = int(t_e2e == label and i_top > 0.6); ok7 = int(t_e2e == label and i_top > 0.7)
        for key, v in (("rec_gt", ok_gt), ("e2e06", ok6), ("e2e07", ok7), ("det06", int(i_top > 0.6))):
            C[key] += v
            if supported:
                C[key + "_supported"] += v
        per_image.append((os.path.basename(path), label, t_gt, t_e2e, ok_gt, ok6, round(float(i_top), 4)))
    n, ns = max(1, C["images"]), max(1, C["supported"])
    res = dict(images=C["images"], supported_labels=C["supported"], missing_files=C["missing_file"],
               rec_gt=C["rec_gt"] / n, e2e_iou06=C["e2e06"] / n, e2e_iou07=C["e2e07"] / n, det_iou06=C["det06"] / n,
               rec_gt_supported=C["rec_gt_supported"] / ns, e2e_iou06_supported=C["e2e06_supported"] / ns,
               e2e_iou07_supported=C["e2e07_supported"] / ns)
    print(json.dumps(res, indent=1))
    print(f"{time.time() - t0:.0f}s, csv {csv_path} ({enc})")
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(dict(args=vars(a), csv=csv_path, encoding=enc, results=res, per_image=per_image),
                  open(a.out, "x", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
