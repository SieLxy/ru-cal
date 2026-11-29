"""End-to-end evaluation: keypoint detector -> corner rectification -> recognizer, on every image of a split.

Protocol (same as CLPRNet/CRPD papers): a prediction is a true positive when its axis-aligned box has IoU > 0.6
with a GT plate AND its recognized string equals the GT text exactly; one-to-one matching (greedy by IoU).
Reported per subset:
  e2e_acc / recall      TP / GT plates with a valid text label            (main per-plate accuracy)
  recall_all            TP / all GT plates (unreadable/"字"/empty labels count as misses; most conservative)
  precision             TP / (predictions - predictions that only overlap an unlabelled GT)  ("ignore" rule)
  precision_strict      TP / all predictions
  f1, f1_strict
  img_all_correct       share of images whose valid GT are all matched and that have no unmatched prediction
  det_recall            share of valid GT with a one-to-one geometric match (IoU > 0.6), text ignored
Timing: detector ms/image, recognizer ms/plate, FPS (decode excluded, batch = all plates of the image).

  python scripts/eval_e2e.py --det runs/det/det_main/weights/best.pt --rec runs/rec/struct_main/best.pt \
      --prep data/crpd_prep --split test --out outputs/eval/e2e/crpd_struct_kpt.json
  --rectify kpt|box|gt   (kpt = ours; box = axis-aligned crop baseline; gt = oracle GT corners, no detector)
"""
import argparse, hashlib, json, os, random, sys, time
from collections import defaultdict
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lpr.common import imread, rectify, PLATE_W, PLATE_H
from lpr.detectors import load_detector
from lpr.models import StructLPR, LPRNetCTC, CTC_KINDS, build_recognizer
from lpr import paths

MARGIN = 0.08
IOU_THR = 0.6
OFFICIAL_IOU = 0.7  # CCPD paper protocol (top-1 box, IoU > 0.7, all characters correct)
KIND_SUBSET = {"single": "crpd1", "double": "crpd2", "multi": "crpdN"}


def load_rec(path, dev):
    ck = torch.load(path, map_location=dev)
    kind = ck["args"]["model"]
    m = build_recognizer(kind)
    m.load_state_dict(ck["model"]); m.to(dev).eval()
    return m, kind


def to_tensor(crops, dev):
    x = torch.from_numpy(np.stack(crops)[:, :, :, ::-1].copy()).permute(0, 3, 1, 2).float()
    return x.div_(255).sub_(0.5).div_(0.5).to(dev)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def greedy_match(pairs):
    """pairs: list of (iou, gi, pi) -> one-to-one matches, highest IoU first."""
    used_g, used_p, out = set(), set(), []
    for v, g, p in sorted(pairs, reverse=True):
        if g not in used_g and p not in used_p:
            used_g.add(g); used_p.add(p); out.append((g, p))
    return out


def clean_dev(prep):
    """Clean-protocol dev split -> (source split, set of image names). See docs/clean_protocol.md."""
    ds = "ccpd" if "ccpd" in prep else "crpd"
    names = {l.strip() for l in open(f"data/clean/{ds}/dev.names", encoding="utf-8") if l.strip()}
    return ("val" if ds == "ccpd" else "train"), names


def load_images(prep, split):
    """-> ordered list of (image_path, label_path, subset, {plate_index: text})"""
    if split == "dev":
        src, keep = clean_dev(prep)
        return [it for it in load_images(prep, src) if os.path.basename(it[0]) in keep]
    texts, subset, order = defaultdict(dict), {}, []
    for line in open(os.path.join(prep, "rec", split + ".tsv"), encoding="utf-8"):
        t = line.rstrip("\n").split("\t")
        if len(t) < 4:
            continue
        img = t[-1]; stem = os.path.splitext(t[0])[0]
        j = int(stem.rsplit("_", 1)[1]) if "_" in stem else 0
        if img not in subset:
            subset[img] = t[2]; order.append(img)
        texts[img][j] = t[1]
    img_dir = os.path.join(prep, "det", "images", split); lab_dir = os.path.join(prep, "det", "labels", split)
    seen = set(order)
    for fn in sorted(os.listdir(img_dir)):  # images whose plates all lack a valid text label
        if fn not in seen:
            order.append(fn); subset[fn] = KIND_SUBSET.get(fn.split("_")[0], "unlabelled")
    return [(os.path.join(img_dir, fn), os.path.join(lab_dir, os.path.splitext(fn)[0] + ".txt"), subset[fn], texts.get(fn, {}))
            for fn in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--rec", required=True)
    ap.add_argument("--prep", default="data/ccpd_prep")
    ap.add_argument("--split", default="test")
    ap.add_argument("--rectify", default="kpt", choices=["kpt", "box", "gt"])
    ap.add_argument("--conf", default="auto", help="detector threshold; auto = select on val split (never on test)")
    ap.add_argument("--val-limit", type=int, default=5000)
    ap.add_argument("--conf-grid", default="0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--clean", type=int, default=0,
                    help="1 = clean protocol: threshold selected on data/clean dev, never on official val/test")
    a = ap.parse_args()
    if a.clean and a.split == "val":
        sys.exit("--clean: official val is not part of the clean protocol; use --split dev")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    det = load_detector(a.det) if a.rectify != "gt" else None
    if det is not None and a.rectify == "kpt" and not det.has_kpt:
        sys.exit(f"{a.det} has no keypoint head: use --rectify box")
    rec, kind = load_rec(a.rec, dev)
    def evaluate(split, limit, conf):
        items = load_images(a.prep, split)
        if split in ("val", "dev"):  # CRPD val is ordered single->double->multi: shuffle (fixed seed) before limiting
            random.Random(0).shuffle(items)
        if limit:
            items = items[: limit]
        grid = sorted({round(float(x), 2) for x in a.conf_grid.split(",")} | {conf})
        CG = {thr: defaultdict(lambda: defaultdict(int)) for thr in grid}
        t_det = t_rec = 0.0; n_rec = 0
        errors, per_image, per_image_official = [], [], []
        OFF = defaultdict(lambda: defaultdict(int))
        for k, (path, lab_path, sub, texts) in enumerate(items):
            img = imread(path); H, W = img.shape[:2]
            gts = []
            for j, line in enumerate(l for l in open(lab_path).read().split("\n") if l.strip()):
                v = list(map(float, line.split()))
                cx, cy, bw, bh = v[1] * W, v[2] * H, v[3] * W, v[4] * H
                gts.append(dict(box=(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2),
                                corners=np.array(v[5:17], np.float32).reshape(4, 3)[:, :2] * [W, H], text=texts.get(j)))
            # ---- predictions
            if a.rectify == "gt":
                preds = [dict(box=g["box"], corners=g["corners"]) for g in gts]
            else:
                if dev == "cuda": torch.cuda.synchronize()
                t0 = time.perf_counter()
                boxes, kps, confs = det.predict(img, imgsz=a.imgsz, conf=min(grid))
                if dev == "cuda": torch.cuda.synchronize()
                t_det += time.perf_counter() - t0
                if kps is None:
                    kps = [None] * len(boxes)
                preds = []
                for b, kp, cf in zip(boxes, kps, confs):
                    x1, y1, x2, y2 = b
                    c = kp if a.rectify == "kpt" else np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
                    preds.append(dict(box=tuple(b), corners=c, conf=float(cf)))
            if preds:
                crops = [rectify(img, p["corners"], PLATE_W, PLATE_H, MARGIN) for p in preds]
                t2 = time.perf_counter()
                with torch.no_grad():
                    out = rec(to_tensor(crops, dev))
                    txt = StructLPR.decode(out[0].float()) if kind not in CTC_KINDS else LPRNetCTC.decode(out.float())
                if dev == "cuda": torch.cuda.synchronize()
                t_rec += time.perf_counter() - t2; n_rec += len(preds)
                for p, s in zip(preds, txt):
                    p["text"] = s
            # ---- matching (for every confidence threshold of the grid; detector runs once at the lowest one)
            ious = {(gi, pi): iou(g["box"], p["box"]) for gi, g in enumerate(gts) for pi, p in enumerate(preds)}
            valid = [gi for gi, g in enumerate(gts) if g["text"]]
            # ---- CCPD official protocol: top-1 (highest-confidence) prediction per image; correct when its box has
            # IoU > 0.7 with a valid GT plate and its text equals that plate's text. Threshold-independent.
            if valid:
                ok = det_ok = ok6 = det_ok6 = 0
                if preds:
                    top = max(range(len(preds)), key=lambda pi: preds[pi].get("conf", 1.0))
                    gi = max(valid, key=lambda g: ious[(g, top)])
                    same = preds[top]["text"] == gts[gi]["text"]
                    det_ok = int(ious[(gi, top)] > OFFICIAL_IOU); ok = int(det_ok and same)
                    det_ok6 = int(ious[(gi, top)] > IOU_THR); ok6 = int(det_ok6 and same)  # ECCV'18 recognition rule
                for key in (sub, "ALL"):
                    c = OFF[key]; c["images"] += 1
                    c["correct"] += ok; c["det_correct"] += det_ok; c["correct06"] += ok6; c["det_correct06"] += det_ok6
                per_image_official.append((os.path.basename(path), sub, ok, det_ok, ok6, det_ok6))
            for thr in grid:
                keep = [pi for pi, p in enumerate(preds) if p.get("conf", 1.0) >= thr - 1e-9]
                tp = greedy_match([(ious[(gi, pi)], gi, pi) for gi in valid for pi in keep
                                   if ious[(gi, pi)] > IOU_THR and preds[pi]["text"] == gts[gi]["text"]])
                geo = greedy_match([(ious[(gi, pi)], gi, pi) for gi in valid for pi in keep if ious[(gi, pi)] > IOU_THR])
                tp_p = {p for _, p in tp}
                # predictions overlapping only an unlabelled GT are ignored in the "ignore" precision
                ignored = {pi for pi in keep if pi not in tp_p and any(
                    ious[(gi, pi)] > IOU_THR for gi, g in enumerate(gts) if not g["text"]) and not any(
                    ious[(gi, pi)] > IOU_THR for gi in valid)}
                fp = len(keep) - len(tp) - len(ignored)
                all_ok = int(len(tp) == len(valid) and fp == 0)
                for key in (sub, "ALL"):
                    c = CG[thr][key]
                    c["images"] += 1; c["gt_valid"] += len(valid); c["gt_all"] += len(gts); c["pred"] += len(keep)
                    c["tp"] += len(tp); c["geo"] += len(geo); c["ignored"] += len(ignored); c["img_all_correct"] += all_ok
                if abs(thr - conf) < 1e-9:
                    per_image.append((os.path.basename(path), sub, len(valid), len(keep), len(tp), fp, all_ok))
                    matched_g = {g: p for g, p in geo}
                    tp_g = {g for g, _ in tp}
                    for gi in valid:
                        if gi not in tp_g:
                            pi = matched_g.get(gi)
                            errors.append((os.path.basename(path), gts[gi]["text"], preds[pi]["text"] if pi is not None else "<miss>"))
            if k % 2000 == 0:
                c = CG[conf]["ALL"]
                print(f"{k}/{len(items)}  recall {c['tp']/max(1,c['gt_valid']):.4f}  precision "
                      f"{c['tp']/max(1,c['pred']-c['ignored']):.4f}  (conf {conf})", flush=True)

        def f1(p, r):
            return 2 * p * r / (p + r) if p + r else 0.0

        def summarize(C):
            res = {}
            for s, c in sorted(C.items()):
                R = c["tp"] / max(1, c["gt_valid"]); P = c["tp"] / max(1, c["pred"] - c["ignored"]); Ps = c["tp"] / max(1, c["pred"])
                Ra = c["tp"] / max(1, c["gt_all"])
                res[s] = dict(images=c["images"], n=c["gt_valid"], n_all=c["gt_all"], pred=c["pred"], tp=c["tp"],
                              det_recall=c["geo"] / max(1, c["gt_valid"]), e2e_acc=R, recall=R, recall_all=Ra,
                              precision=P, precision_strict=Ps, f1=f1(P, R), f1_strict=f1(Ps, Ra),
                              img_all_correct=c["img_all_correct"] / max(1, c["images"]))
            return res
        res = summarize(CG[conf])
        grid_res = {f"{thr:.2f}": summarize(CG[thr])["ALL"] for thr in grid}
        timing = dict(det_ms=1000 * t_det / max(1, len(items)), rec_ms_per_plate=1000 * t_rec / max(1, n_rec),
                      fps=len(items) / max(1e-9, t_det + t_rec), conf=conf, imgsz=a.imgsz)
        official = {s: dict(images=c["images"], acc=c["correct"] / max(1, c["images"]),
                            det_acc=c["det_correct"] / max(1, c["images"]), correct=c["correct"], det_correct=c["det_correct"],
                            acc06=c["correct06"] / max(1, c["images"]), det_acc06=c["det_correct06"] / max(1, c["images"]))
                    for s, c in sorted(OFF.items())}
        return res, grid_res, timing, errors, per_image, official, per_image_official

    # threshold: chosen on the val split (max F1 over ALL, ties -> image accuracy, then lower thr); never on test
    if a.conf == "auto":
        sel_split = "dev" if a.clean else "val"
        if a.rectify == "gt" or a.split == sel_split:
            conf = 0.25
        else:
            key = paths.conf_select_key(a.det, a.rec, a.imgsz, a.rectify, a.prep + ("#clean" if a.clean else ""))
            sel_path = paths.conf_select_path(key)
            if os.path.exists(sel_path):
                conf = json.load(open(sel_path))["conf"]
            else:
                print(f"[conf auto] selecting threshold on {a.prep} {sel_split} (<= {a.val_limit} images) ...", flush=True)
                _, g, *_ = evaluate(sel_split, a.val_limit, 0.25)
                best = max(g.items(), key=lambda kv: (round(kv[1]["f1"], 6), round(kv[1]["img_all_correct"], 6), -float(kv[0])))
                conf = float(best[0])
                os.makedirs(os.path.dirname(sel_path), exist_ok=True)
                json.dump(dict(conf=conf, det=a.det, rec=a.rec, imgsz=a.imgsz, rectify=a.rectify, prep=a.prep,
                               val_limit=a.val_limit, val_grid=g), open(sel_path, "w"), indent=1)
            print(f"[conf auto] using conf = {conf} (selected on {sel_split})", flush=True)
    else:
        conf = round(float(a.conf), 2)
    res, grid_res, timing, errors, per_image, official, per_image_official = evaluate(a.split, a.limit, conf)
    a.conf = conf
    print(f"official top-1 (IoU>{OFFICIAL_IOU} + exact text): " +
          "  ".join(f"{s} {100*v['acc']:.2f}/{100*v['acc06']:.2f}(IoU>0.6)" for s, v in official.items()))
    print(f"{'subset':12s} {'imgs':>6s} {'GT':>6s} {'R':>7s} {'P':>7s} {'F1':>7s} {'R_all':>7s} {'P_strict':>8s} {'img_ok':>7s} {'detR':>7s}")
    for s, v in res.items():
        print(f"{s:12s} {v['images']:6d} {v['n']:6d} {100*v['recall']:7.2f} {100*v['precision']:7.2f} {100*v['f1']:7.2f} "
              f"{100*v['recall_all']:7.2f} {100*v['precision_strict']:8.2f} {100*v['img_all_correct']:7.2f} {100*v['det_recall']:7.2f}")
    print(timing)
    print("conf grid (ALL):", "  ".join(f"{t}: F1 {100*v['f1']:.2f} img {100*v['img_all_correct']:.2f}" for t, v in grid_res.items()))
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(dict(args=vars(a), protocol="AABB IoU>0.6 + exact text, one-to-one greedy",
                       results=res, conf_grid=grid_res, timing=timing, errors=errors[:3000], per_image=per_image,
                       official_protocol=f"top-1 prediction per image (detector conf >= {min(float(x) for x in a.conf_grid.split(','))}), "
                                         f"AABB IoU>{OFFICIAL_IOU} (acc) or IoU>{IOU_THR} (acc06) with a valid GT + exact text",
                       official=official, per_image_official=per_image_official),
                  open(a.out, "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
