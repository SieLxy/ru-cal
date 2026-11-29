"""Corner-localization uncertainty study on clean dev only (never test, never holdout).

  detect: run the keypoint detector on CCPD clean dev, a degraded copy of it (deterministic darkening / blur /
          down-scaling of the full image, a dev-side proxy for CCPD db / blur which only exist in test) and CRPD
          clean dev; cache GT and predicted corners + image-quality features.
  run:    (C) real corner-error distribution in the GT plate frame, fitted with 2-fold cross-fitting by image;
          (B0-B7) test-time multi-hypothesis rectification, fusion rules and the candidate oracle, evaluated on the
          fold the error model was NOT fitted on.
Writes only under --out (refuses to overwrite files).
  python scripts/corner_unc_dev.py detect --out outputs/analysis/corner_unc_20261124
  python scripts/corner_unc_dev.py run    --out outputs/analysis/corner_unc_20261124
"""
import argparse, hashlib, json, os, pickle, sys, time
from collections import defaultdict
import cv2
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from lpr.common import imread, rectify, PLATE_W, PLATE_H, CHARS
from eval_e2e import load_images, load_rec, to_tensor, iou, greedy_match, MARGIN, IOU_THR

DATASETS = [("ccpd", "data/ccpd_prep", False), ("ccpd_deg", "data/ccpd_prep", True), ("crpd", "data/crpd_prep", False)]
U = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
UNI_J = 0.06  # same magnitude as the training-time corner jitter (lpr/data.py strong_degrade)


def h32(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def degrade_full(img, key):
    """Deterministic full-image degradation keyed by file name: dark, blur, low-res, or dark + blur."""
    rng = np.random.RandomState(h32("deg/" + key))
    mode = rng.choice(["dark", "blur", "lowres", "dark_blur"])
    im = img.astype(np.float32)
    if "dark" in mode:
        im = np.clip(im * rng.uniform(0.2, 0.45) + rng.uniform(-10, 5), 0, 255)
        im = 255.0 * (im / 255.0) ** rng.uniform(1.2, 2.0)
        im = np.clip(im + rng.randn(*im.shape) * rng.uniform(2, 8), 0, 255)
    im = im.astype(np.uint8)
    if "blur" in mode:
        k = int(rng.choice([9, 13, 17, 21]))
        if rng.rand() < 0.5:
            im = cv2.GaussianBlur(im, (k, k), 0)
        else:
            ker = np.zeros((k, k), np.float32); ker[k // 2, :] = 1.0 / k
            rot = cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), float(rng.uniform(0, 180)), 1)
            im = cv2.filter2D(im, -1, cv2.warpAffine(ker, rot, (k, k)))
    if mode == "lowres":
        H, W = im.shape[:2]; s = rng.uniform(0.15, 0.3)
        im = cv2.resize(cv2.resize(im, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA), (W, H))
    return im, str(mode)


def read_gts(lab_path, texts, W, H):
    gts = []
    for j, line in enumerate(l for l in open(lab_path).read().split("\n") if l.strip()):
        v = list(map(float, line.split()))
        cx, cy, bw, bh = v[1] * W, v[2] * H, v[3] * W, v[4] * H
        gts.append(dict(box=(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2),
                        corners=(np.array(v[5:17], np.float32).reshape(4, 3)[:, :2] * [W, H]).astype(np.float32),
                        text=texts.get(j)))
    return gts


def quality(crop):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(g.mean()), float(cv2.Laplacian(g, cv2.CV_32F).var())


def to_frame(H, pts):
    return cv2.perspectiveTransform(np.asarray(pts, np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)


def cmd_detect(a):
    from ultralytics import YOLO
    det = YOLO(a.det)
    out = os.path.join(a.out, "dets.pkl")
    if os.path.exists(out):
        sys.exit(f"{out} exists: refusing to overwrite")
    os.makedirs(a.out, exist_ok=True)
    recs, t0 = [], time.time()
    for tag, prep, deg in DATASETS:
        items = load_images(prep, "dev")
        if a.limit:
            items = items[: a.limit]
        for k, (path, lab, sub, texts) in enumerate(items):
            fn = os.path.basename(path)
            img = imread(path); mode = None
            if deg:
                img, mode = degrade_full(img, fn)
            H, W = img.shape[:2]
            r = det.predict(img, imgsz=640, conf=0.25, verbose=False)[0]
            kp = np.ascontiguousarray(r.keypoints.xy.cpu().numpy())
            kc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(kp.shape[:2])
            preds = []
            for b, p, c, cf in zip(r.boxes.xyxy.cpu().numpy(), kp, kc, r.boxes.conf.cpu().numpy()):
                q = quality(rectify(img, p, PLATE_W, PLATE_H, MARGIN))
                preds.append(dict(box=tuple(map(float, b)), kp=p.astype(np.float32), kpconf=c.astype(np.float32),
                                  conf=float(cf), bright=q[0], lapvar=q[1]))
            recs.append(dict(ds=tag, fn=fn, path=path, sub=sub, mode=mode, fold=h32("fold/" + fn) % 2,
                             gts=read_gts(lab, texts, W, H), preds=preds))
            if k % 1000 == 0:
                print(f"[{tag}] {k}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    pickle.dump(dict(det=a.det, created=time.strftime("%Y-%m-%d %H:%M:%S"), recs=recs), open(out, "xb"))
    print(f"saved {len(recs)} images -> {out} ({time.time() - t0:.0f}s)")


def match(r, conf):
    """-> list of (pred_index, gt_index) one-to-one IoU>0.6 matches among kept preds and valid GTs, + kept, valid."""
    keep = [i for i, p in enumerate(r["preds"]) if p["conf"] >= conf - 1e-9]
    valid = [g for g, x in enumerate(r["gts"]) if x["text"]]
    pairs = [(iou(r["gts"][g]["box"], r["preds"][i]["box"]), g, i) for g in valid for i in keep]
    return [(i, g) for g, i in greedy_match([p for p in pairs if p[0] > IOU_THR])], keep, valid


def correction(p_kp, g_kp):
    """GT corners expressed in the predicted plate frame (unit square) minus the unit square: 8-dim, plate units.
    Sampling c and warping U + c back through the predicted frame proposes corrected corners."""
    Hp_inv = cv2.getPerspectiveTransform(p_kp.astype(np.float32), U)
    return (to_frame(Hp_inv, g_kp) - U).reshape(-1)


def feats(p):
    w = float(np.linalg.norm(p["kp"][1] - p["kp"][0]) + np.linalg.norm(p["kp"][2] - p["kp"][3])) / 2
    return np.float32([1.0, float(p["kpconf"].mean()), float(p["kpconf"].min()), p["conf"], p["bright"] / 255.0,
                       np.log1p(p["lapvar"]) / 10.0, np.log(max(w, 4.0)) / 6.0])


def convex(q):
    def cr(u, v):
        return float(u[0] * v[1] - u[1] * v[0])
    s = [cr(q[(i + 1) % 4] - q[i], q[(i + 2) % 4] - q[(i + 1) % 4]) for i in range(4)]
    return all(x > 0 for x in s) or all(x < 0 for x in s)


class ErrModel:
    """Linear regression of log |c| on test-observable features -> uncertainty score; tertile bins of the score,
    each with its own Gaussian (mean, covariance) of the 8-dim correction c. Fitted on one fold only."""
    def __init__(self, X, C):
        y = np.log(np.linalg.norm(C, axis=1) + 1e-4)
        self.w = np.linalg.lstsq(X, y, rcond=None)[0]
        s = X @ self.w
        self.cuts = np.quantile(s, [1 / 3, 2 / 3])
        self.glob = (C.mean(0), np.cov(C.T) + 1e-8 * np.eye(8))
        self.bins = []
        for b in range(3):
            m = self.bin_of(s) == b
            self.bins.append((C[m].mean(0), np.cov(C[m].T) + 1e-8 * np.eye(8)))
        self.r2 = 1 - ((y - s) ** 2).mean() / y.var()

    def score(self, x):
        return float(x @ self.w)

    def bin_of(self, s):
        return np.searchsorted(self.cuts, s)


def summary_c(C):
    sd = C.std(0).reshape(4, 2)
    return dict(n=int(len(C)), mean=C.mean(0).round(4).reshape(4, 2).tolist(), std=sd.round(4).tolist(),
                std_x=float(sd[:, 0].mean()), std_y=float(sd[:, 1].mean()),
                median_norm=float(np.median(np.linalg.norm(C, axis=1))),
                corr=np.corrcoef(C.T).round(2).tolist())


NS = 7  # samples per proposal family; K=8 = original + 7, K=4 = original + first 3


def propose(p_kp, deltas):
    Hp = cv2.getPerspectiveTransform(U, p_kp.astype(np.float32))
    out = []
    for d in deltas:
        q = to_frame(Hp, U + d.reshape(4, 2))
        out.append(q if convex(q) else p_kp)
    return out


def fuse(probs, strs, scores, rule):
    if rule == "probavg":
        ids = probs.mean(0).argmax(-1)
        return "".join(CHARS[i] for i in ids if i != 0)
    if rule == "maxconf":
        return strs[int(np.argmax(scores))]
    tally = defaultdict(float)  # vote, ties -> summed score
    for s, sc in zip(strs, scores):
        tally[s] += 1 + 1e-3 * sc
    return max(tally, key=tally.get)


def cmd_run(a):
    out_json = os.path.join(a.out, "results.json")
    if os.path.exists(out_json):
        sys.exit(f"{out_json} exists: refusing to overwrite")
    D = pickle.load(open(os.path.join(a.out, "dets.pkl"), "rb"))
    recs = D["recs"]
    # ---- pass 1: corrections of matched predictions, error models per fold
    for r in recs:
        r["m"], r["keep"], r["valid"] = match(r, a.conf)
    rows = []  # (ds, mode, sub, fold, c, x, width_px)
    for r in recs:
        for i, g in r["m"]:
            p = r["preds"][i]
            rows.append((r["ds"], r["mode"], r["sub"], r["fold"], correction(p["kp"], r["gts"][g]["corners"]), feats(p)))
    C = np.stack([x[4] for x in rows]); X = np.stack([x[5] for x in rows])
    ds_ = np.array([x[0] for x in rows]); fold_ = np.array([x[3] for x in rows])
    models = {f: ErrModel(X[fold_ == f], C[fold_ == f]) for f in (0, 1)}
    err = dict(all={d: summary_c(C[ds_ == d]) for d in np.unique(ds_)},
               by_mode={m: summary_c(C[np.array([x[1] == m for x in rows])]) for m in ("dark", "blur", "lowres", "dark_blur")},
               model_r2={f: float(models[f].r2) for f in (0, 1)},
               bins={f: [dict(mean_norm=float(np.linalg.norm(mu)), std=np.sqrt(np.diag(S)).round(4).tolist())
                         for mu, S in models[f].bins] for f in (0, 1)},
               uniform_train_jitter_std=UNI_J / (1 - 2 * MARGIN) / np.sqrt(3))
    # literature assumption N(0, 4 px) in plate units, using each dataset's median predicted plate width / height
    for d in np.unique(ds_):
        ws = [np.linalg.norm(r["preds"][i]["kp"][1] - r["preds"][i]["kp"][0]) for r in recs if r["ds"] == d for i, _ in r["m"]]
        hs = [np.linalg.norm(r["preds"][i]["kp"][3] - r["preds"][i]["kp"][0]) for r in recs if r["ds"] == d for i, _ in r["m"]]
        err["all"][d].update(median_w_px=float(np.median(ws)), median_h_px=float(np.median(hs)),
                             lit4px_std_x=4 / float(np.median(ws)), lit4px_std_y=4 / float(np.median(hs)))
    print(json.dumps(err["all"], indent=0)[:3000], flush=True)
    # ---- pass 2: recognition of all proposals
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rec, kind = load_rec(a.rec, dev)
    assert kind != "ctc", "slot-wise fusion needs the StructLPR recognizer"
    ju = UNI_J / (1 - 2 * MARGIN)
    METHODS = ["B0", "B1_uni4", "B2_uni8", "B3g_glob8", "B3_cond8", "B3b_bias1", "B4_cond8_maxconf", "B4_cond8_vote",
               "B5_adaptK", "B6_oracle_uni8", "B6_oracle_cond8", "B7_gt"]
    per_img = []  # (ds, mode, sub, n_valid, n_pred_eff, {method: tp}, {method: K})
    t0 = time.time()
    for k, r in enumerate(recs):
        img = imread(r["path"])
        if r["ds"] == "ccpd_deg":
            img, _ = degrade_full(img, r["fn"])
        mdl = models[1 - r["fold"]]
        gt_of = {i: g for i, g in r["m"]}
        ignored = sum(1 for i in r["keep"] if i not in gt_of and any(
            iou(x["box"], r["preds"][i]["box"]) > IOU_THR for x in r["gts"] if not x["text"]))
        tp = defaultdict(int); kk = defaultdict(int); plates = []
        for i in r["keep"]:
            p = r["preds"][i]
            if i not in gt_of:  # unmatched prediction: a false positive whatever its text; K counted as 1
                for mth in METHODS:
                    kk[mth] += 1
                continue
            g = r["gts"][gt_of[i]]
            rng = np.random.RandomState(h32(f"cand/{r['ds']}/{r['fn']}/{i}"))
            x = feats(p); s = mdl.score(x); b = int(mdl.bin_of(s))
            mu_g, S_g = mdl.glob; mu_b, S_b = mdl.bins[b]
            quads = [p["kp"], g["corners"]]
            quads += propose(p["kp"], rng.uniform(-ju, ju, (NS, 8)))
            quads += propose(p["kp"], rng.multivariate_normal(mu_g, S_g, NS))
            quads += propose(p["kp"], rng.multivariate_normal(mu_b, S_b, NS))
            quads += propose(p["kp"], mu_b[None])
            crops = [rectify(img, q, PLATE_W, PLATE_H, MARGIN) for q in quads]
            with torch.no_grad():
                pr = rec(to_tensor(crops, dev))[0].float().softmax(-1).cpu().numpy()  # N,8,C
            strs = ["".join(CHARS[j] for j in row if j != 0) for row in pr.argmax(-1)]
            sc = pr.max(-1).prod(-1)
            O, G, UN, GL, CO, BI = 0, 1, slice(2, 2 + NS), slice(2 + NS, 2 + 2 * NS), slice(2 + 2 * NS, 2 + 3 * NS), 2 + 3 * NS
            def fam(sl, K):
                idx = [O] + list(range(sl.start, sl.stop))[: K - 1]
                return pr[idx], [strs[j] for j in idx], sc[idx]
            K_ad = (1, 4, 8)[b]
            txt = {"B0": strs[O], "B7_gt": strs[G], "B3b_bias1": strs[BI],
                   "B1_uni4": fuse(*fam(UN, 4), "probavg"), "B2_uni8": fuse(*fam(UN, 8), "probavg"),
                   "B3g_glob8": fuse(*fam(GL, 8), "probavg"), "B3_cond8": fuse(*fam(CO, 8), "probavg"),
                   "B4_cond8_maxconf": fuse(*fam(CO, 8), "maxconf"), "B4_cond8_vote": fuse(*fam(CO, 8), "vote"),
                   "B5_adaptK": fuse(*fam(CO, K_ad), "probavg") if K_ad > 1 else strs[O]}
            pok = {}
            for mth in METHODS:
                if mth.startswith("B6"):
                    sl = UN if "uni" in mth else CO
                    ok = any(s_ == g["text"] for s_ in [strs[O]] + strs[sl])
                else:
                    ok = txt[mth] == g["text"]
                tp[mth] += int(ok); pok[mth] = bool(ok)
                kk[mth] += {"B0": 1, "B7_gt": 1, "B3b_bias1": 1, "B1_uni4": 4, "B5_adaptK": K_ad}.get(mth, 8)
            plates.append((b, pok))
        per_img.append((r["ds"], r["mode"], r["sub"], len(r["valid"]), len(r["keep"]) - ignored, dict(tp), dict(kk), plates))
        if k % 1000 == 0:
            print(f"{k}/{len(recs)} {time.time() - t0:.0f}s", flush=True)
    res = report(per_img, METHODS, a.boot)
    json.dump(dict(det=D["det"], rec=a.rec, conf=a.conf, error_model=err, results=res,
                   note="clean dev only; error models fitted on the other image fold (2-fold cross-fitting)"),
              open(out_json, "x", encoding="utf-8"), ensure_ascii=False, indent=1)
    pickle.dump(per_img, open(os.path.join(a.out, "per_image.pkl"), "xb"))
    print(f"done {time.time() - t0:.0f}s -> {out_json}")


def f1_of(rows, m):
    tp = sum(r[5].get(m, 0) for r in rows); g = sum(r[3] for r in rows); p = sum(r[4] for r in rows)
    R, P = tp / max(1, g), tp / max(1, p)
    return 2 * P * R / (P + R) if P + R else 0.0


def report(per_img, methods, nboot):
    groups = {"ALL": per_img}
    for key in sorted({r[0] for r in per_img}):
        groups[key] = [r for r in per_img if r[0] == key]
    for key in sorted({r[1] for r in per_img if r[1]}):
        groups["ccpd_deg/" + key] = [r for r in per_img if r[1] == key]
    for key in sorted({r[2] for r in per_img if r[0] == "crpd"}):
        groups["crpd/" + key] = [r for r in per_img if r[0] == "crpd" and r[2] == key]
    rng = np.random.RandomState(0); res = {}
    for gname, rows in groups.items():
        n = len(rows)
        tp = np.array([[r[5].get(m, 0) for m in methods] for r in rows], np.float64)
        gv = np.array([r[3] for r in rows], np.float64); pv = np.array([r[4] for r in rows], np.float64)
        def f1v(idx):
            T = tp[idx].sum(0); G = gv[idx].sum(); P = pv[idx].sum()
            R_, P_ = T / max(1, G), T / max(1, P)
            return np.where(R_ + P_ > 0, 2 * R_ * P_ / np.maximum(R_ + P_, 1e-12), 0)
        base = f1v(np.arange(n))
        boots = np.stack([f1v(rng.randint(0, n, n)) for _ in range(nboot)])
        d = boots - boots[:, :1]
        plates = [pl for r in rows for pl in r[7]]
        g = {}
        for j, m in enumerate(methods):
            fixed = sum(1 for _, o in plates if o[m] and not o["B0"])
            broken = sum(1 for _, o in plates if o["B0"] and not o[m])
            g[m] = dict(f1=100 * base[j], diff=100 * (base[j] - base[0]),
                        ci=[100 * float(np.percentile(d[:, j], 2.5)), 100 * float(np.percentile(d[:, j], 97.5))],
                        fixed=fixed, broken=broken, mean_K=sum(r[6].get(m, 0) for r in rows) / max(1, sum(r[4] for r in rows)))
        gap = g["B7_gt"]["f1"] - g["B0"]["f1"]
        for m in methods:
            g[m]["gap_recovered"] = (g[m]["f1"] - g["B0"]["f1"]) / gap if abs(gap) > 1e-6 else None
        g["_n_images"] = n; g["_n_plates_matched"] = len(plates)
        g["_bin_acc_B0"] = {b: float(np.mean([o["B0"] for bb, o in plates if bb == b])) if any(bb == b for bb, _ in plates)
                            else None for b in range(3)}
        res[gname] = g
    print(f"{'group':22s} " + " ".join(f"{m[:12]:>12s}" for m in methods))
    for gname, g in res.items():
        print(f"{gname:22s} " + " ".join(f"{g[m]['f1']:12.2f}" for m in methods))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["detect", "run"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--det", default="runs/det/det_main/weights/best.pt")
    ap.add_argument("--rec", default="outputs/rec/structlpr/struct_strong/best.pt")
    ap.add_argument("--conf", type=float, default=0.3, help="frozen detector threshold (selected earlier on clean dev)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0, help="smoke test only")
    a = ap.parse_args()
    cmd_detect(a) if a.cmd == "detect" else cmd_run(a)


if __name__ == "__main__":
    main()
