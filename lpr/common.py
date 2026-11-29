"""Shared utilities: charset, CCPD filename parsing, plate rectification."""
import os
import numpy as np
import cv2

PROVINCES = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣", "鲁", "豫",
             "鄂", "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新", "警", "学", "O"]
ALPHABETS = list("ABCDEFGHJKLMNPQRSTUVWXYZ") + ["O"]
ADS = list("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789") + ["O"]

# Recognizer charset: index 0 is the CTC blank / padding token.
# Superset of CCPD charset plus special CRPD/CBLPRD characters.
EXTRA = list("警学港澳挂使领临") + ["I", "O"]
CHARS = ["<blank>"] + sorted(set(PROVINCES[:-1] + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") + EXTRA))
CHAR2IDX = {c: i for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS)

# Rectified plate size (W,H) and margin used when cropping, so that corner jitter
# at training time still sees the plate border context.
PLATE_W, PLATE_H = 192, 64


def parse_ccpd_name(fname):
    """Parse a CCPD filename -> dict(bbox, corners(4x2, TL,TR,BR,BL), text, area_tilt...)."""
    stem = os.path.splitext(os.path.basename(fname))[0]
    f = stem.split("-")
    if len(f) != 7:
        return None
    try:
        (x1, y1), (x2, y2) = [tuple(map(int, p.split("&"))) for p in f[2].split("_")]
        verts = [tuple(map(int, p.split("&"))) for p in f[3].split("_")]  # BR, BL, TL, TR
        idx = list(map(int, f[4].split("_")))
        text = PROVINCES[idx[0]] + ALPHABETS[idx[1]] + "".join(ADS[i] for i in idx[2:])
    except Exception:
        return None
    br, bl, tl, tr = verts
    corners = np.array([tl, tr, br, bl], dtype=np.float32)
    h, v = f[1].split("_")
    return dict(bbox=(x1, y1, x2, y2), corners=corners, text=text,
                horizon=int(h), vertical=int(v), brightness=int(f[5]), blur=int(f[6]))


def order_corners(pts):
    """Order 4 points as TL,TR,BR,BL (robust to arbitrary start order)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def rectify(img, corners, out_w=PLATE_W, out_h=PLATE_H, margin=0.0):
    """Perspective-warp the plate quadrilateral to an out_w x out_h rectangle.
    margin: fraction of plate size added around the plate (context for jitter)."""
    mx, my = out_w * margin, out_h * margin
    dst = np.array([[mx, my], [out_w - 1 - mx, my], [out_w - 1 - mx, out_h - 1 - my], [mx, out_h - 1 - my]],
                   dtype=np.float32)
    M = cv2.getPerspectiveTransform(np.asarray(corners, dtype=np.float32), dst)
    return cv2.warpPerspective(img, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def imread(path):
    """cv2.imread that tolerates non-ASCII paths on Windows."""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def encode(text):
    return [CHAR2IDX[c] for c in text]


def decode_greedy(ids):
    return "".join(CHARS[i] for i in ids if i != 0)
