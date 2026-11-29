"""Detection feasibility study (D0-D8) on clean dev only; detector and recognizer frozen, no training.

  run:    for each dev image run several detection views at a very low threshold (0.01), recognize every candidate
          with the frozen recognizer, recognize the GT-corner crops (D8), cache everything.
          views: s640 (D0/D1), s640w (NMS IoU 0.95 ~ pre-NMS, D2), s960 / s1280 (D3), tile (2x2 tiles, D4),
                 gamma / clahe (D5); D6 = unions, D7 = oracles (computed in `report`).
  report: thresholds and learned scorers are cross-fitted by image fold (select on one fold, score the other).
Data: CCPD clean dev (subsample), its deterministic degraded copy (same as corner_unc_dev.py), CRPD clean dev.
Writes only under --out and refuses to overwrite.
  python scripts/det_feasibility.py run    --out outputs/analysis/det_feas_20261124
  python scripts/det_feasibility.py report --out outputs/analysis/det_feas_20261124
"""
import argparse, json, os, pickle, re, sys, time
import cv2
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from lpr.common import imread, rectify, PLATE_W, PLATE_H, CHARS
from eval_e2e import load_images, load_rec, to_tensor, iou, greedy_match, MARGIN, IOU_THR
from corner_unc_dev import degrade_full, read_gts, quality, h32

VIEWS = ["s640", "s640w", "s960", "s1280", "tile", "gamma", "clahe"]
D0_CONF = 0.3
LOW = 0.01
PLATE_RE = re.compile(r"^[一-鿿][A-Z][A-Z0-9]{5,6}$")


def gamma_img(img, g=0.6):
    lut = (255.0 * (np.arange(256) / 255.0) ** g).clip(0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def clahe_img(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def nms(boxes, scores, thr=0.5):
    order = np.argsort(-scores); keep = []
    while len(order):
        i = order[0]; keep.append(i)
        order = np.array([j for j in order[1:] if iou(boxes[i], boxes[j]) <= thr], int)
    return keep


def parse(r, dx=0, dy=0):
    b = r.boxes.xyxy.cpu().numpy().astype(np.float32) + [dx, dy, dx, dy]
    kp = np.ascontiguousarray(r.keypoints.xy.cpu().numpy()).astype(np.float32) + [dx, dy]
    kc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(kp.shape[:2], np.float32)
    return [dict(box=tuple(map(float, bb)), kp=k, kpconf=float(c.mean()), conf=float(cf))
            for bb, k, c, cf in zip(b, kp, kc, r.boxes.conf.cpu().numpy())]


def detect_views(det, img, sync):
    out, ms = {}, {}
    H, W = img.shape[:2]
    def run(name, fn):
        sync(); t = time.perf_counter(); out[name] = fn(); sync(); ms[name] = 1000 * (time.perf_counter() - t)
    P = lambda im, sz=640, nms_iou=0.7: parse(det.predict(im, imgsz=sz, conf=LOW, iou=nms_iou, max_det=50, verbose=False)[0])
    run("s640", lambda: P(img))
    run("s640w", lambda: P(img, nms_iou=0.95))
    run("s960", lambda: P(img, 960))
    run("s1280", lambda: P(img, 1280))
    def tiles():
        tw, th = int(W * 0.625), int(H * 0.625); cands = []
        offs = [(x, y) for y in (0, H - th) for x in (0, W - tw)]
        cands = P(img)  # SAHI-style: full-image pass + tiles (large plates are cut in every tile)
        rs = det.predict([img[y:y + th, x:x + tw] for x, y in offs], imgsz=640, conf=LOW, max_det=50, verbose=False)
        for (x, y), r in zip(offs, rs):
            for c in parse(r, x, y):  # drop plates cut by an interior tile edge (they are complete in the other tile)
                b = c["box"]; e = 3
                cut = (x + tw < W and b[2] > x + tw - e) or (x > 0 and b[0] < x + e) or \
                      (y + th < H and b[3] > y + th - e) or (y > 0 and b[1] < y + e)
                if not cut:
                    cands.append(c)
        if not cands:
            return []
        k = nms([c["box"] for c in cands], np.array([c["conf"] for c in cands]))
        return [cands[i] for i in k]
    run("tile", tiles)
    run("gamma", lambda: P(gamma_img(img)))
    run("clahe", lambda: P(clahe_img(img)))
    return out, ms


def rec_batch(rec, dev, crops):
    if not crops:
        return []
    res = []
    for s in range(0, len(crops), 128):
        with torch.no_grad():
            logits, lt = rec(to_tensor(crops[s:s + 128], dev))[:2]
        lp = logits.float().log_softmax(-1); ll = lt.float().log_softmax(-1)
        mx, am = lp.max(-1)
        for i in range(len(am)):
            ids = am[i].tolist(); txt = "".join(CHARS[j] for j in ids if j != 0)
            nz = [k for k, j in enumerate(ids) if j != 0]
            L8 = int(len(txt) == 8)
            seq = float(mx[i, nz].sum() + ll[i, L8]) if nz else -99.0
            res.append(dict(text=txt, seq=seq, minp=float(mx[i, nz].exp().min()) if nz else 0.0,
                            lenp=float(ll[i, L8].exp())))
    return res
def gt_feats(img, g):
    c = g["corners"]
    q = quality(rectify(img, c, PLATE_W, PLATE_H, MARGIN))
    top = c[1] - c[0]
    return dict(bright=q[0], lapvar=q[1], h_px=float(g["box"][3] - g["box"][1]), w_px=float(g["box"][2] - g["box"][0]),
                tilt=float(abs(np.degrees(np.arctan2(top[1], top[0])))))


def cmd_run(a):
    from ultralytics import YOLO
    out = os.path.join(a.out, "cands.pkl")
    if os.path.exists(out):
        sys.exit(f"{out} exists: refusing to overwrite")
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    det = YOLO(a.det); rec, _ = load_rec(a.rec, dev)
    sets = [("ccpd", "data/ccpd_prep", False), ("ccpd_deg", "data/ccpd_prep", True), ("crpd", "data/crpd_prep", False)]
    warm = imread(load_images(sets[0][1], "dev")[0][0])
    for _ in range(3):  # GPU warm-up so the first view's latency is not inflated
        detect_views(det, warm, sync); rec_batch(rec, dev, [rectify(warm, np.float32([[0, 0], [99, 0], [99, 30], [0, 30]]), PLATE_W, PLATE_H, MARGIN)])
    recs, t0 = [], time.time()
    for tag, prep, deg in sets:
        items = load_images(prep, "dev")
        if tag == "ccpd":  # clean CCPD dev is ~100% correct: a hash subsample is enough
            items = [it for it in items if h32("sub/" + os.path.basename(it[0])) % 1000 < a.ccpd_frac * 1000]
        if a.limit:
            items = items[: a.limit]
        for k, (path, lab, sub, texts) in enumerate(items):
            fn = os.path.basename(path); img = imread(path); mode = None
            if deg:
                img, mode = degrade_full(img, fn)
            H, W = img.shape[:2]
            gts = read_gts(lab, texts, W, H)
            views, ms = detect_views(det, img, sync)
            flat = [(v, c) for v in VIEWS for c in views[v]]
            crops = [rectify(img, c["kp"], PLATE_W, PLATE_H, MARGIN) for _, c in flat]
            crops += [rectify(img, g["corners"], PLATE_W, PLATE_H, MARGIN) for g in gts]
            sync(); t = time.perf_counter()
            rr = rec_batch(rec, dev, crops); sync(); rec_ms = 1000 * (time.perf_counter() - t)
            for (v, c), r in zip(flat, rr):
                c.update(r); c.pop("kp")
            for g, r in zip(gts, rr[len(flat):]):
                g["gt_read"] = r["text"]; g.update(gt_feats(img, g)); g.pop("corners")
            recs.append(dict(ds=tag, fn=fn, sub=sub, mode=mode, fold=h32("fold/" + fn) % 2, gts=gts, views=views,
                             ms=ms, rec_ms=rec_ms, n_rec=len(crops)))
            if k % 500 == 0:
                print(f"[{tag}] {k}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    pickle.dump(dict(det=a.det, rec=a.rec, views=VIEWS, created=time.strftime("%Y-%m-%d %H:%M:%S"), recs=recs),
                open(out, "xb"))
    print(f"saved {len(recs)} images -> {out} ({time.time() - t0:.0f}s)")


# ---------------------------------------------------------------- report helpers
def match_img(gts, cands):
    """eval_e2e rules -> tp (gi set), geo {gi: ci}, fp count, ignored count."""
    valid = [i for i, g in enumerate(gts) if g["text"]]
    I = {(gi, ci): iou(gts[gi]["box"], c["box"]) for gi in range(len(gts)) for ci, c in enumerate(cands)}
    tp = greedy_match([(I[g, c], g, c) for g in valid for c in range(len(cands))
                       if I[g, c] > IOU_THR and cands[c]["text"] == gts[g]["text"]])
    geo = greedy_match([(I[g, c], g, c) for g in valid for c in range(len(cands)) if I[g, c] > IOU_THR])
    tpc = {c for _, c in tp}
    ign = [c for c in range(len(cands)) if c not in tpc and not any(I[g, c] > IOU_THR for g in valid)
           and any(I[g, c] > IOU_THR for g in range(len(gts)) if not gts[g]["text"])]
    return {g for g, _ in tp}, dict(geo), len(cands) - len(tp) - len(ign), len(ign), I, valid


def counts(recs, select):
    """select(rec) -> kept candidate list. Returns per-image arrays (tp, n_valid, fp)."""
    T, N, F = [], [], []
    for r in recs:
        tp, _, fp, _, _, valid = match_img(r["gts"], select(r))
        T.append(len(tp)); N.append(len(valid)); F.append(fp)
    return np.array(T), np.array(N), np.array(F)


def f1_from(T, N, F):
    t, n, f = T.sum(), N.sum(), F.sum()
    R = t / max(1, n); P = t / max(1, t + f)
    return 100 * (2 * P * R / (P + R) if P + R else 0), 100 * P, 100 * R


def boot_diff(A, B, nb=1000, seed=0):
    """paired image bootstrap of F1(B) - F1(A); A, B = (T, N, F) arrays."""
    rng = np.random.RandomState(seed); n = len(A[0]); d = []
    for _ in range(nb):
        i = rng.randint(0, n, n)
        d.append(f1_from(*(x[i] for x in B))[0] - f1_from(*(x[i] for x in A))[0])
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def union(r, views, thr):
    c = [x for v in views for x in r["views"][v] if x["conf"] >= thr]
    if not c:
        return []
    return [c[i] for i in nms([x["box"] for x in c], np.array([x["conf"] for x in c]))]
GRID = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def crossfit_thr(recs, make, grid=GRID):
    """make(thr) -> select fn. Threshold chosen on one fold (max F1), applied to the other. -> (T,N,F), thrs."""
    per = {t: counts(recs, make(t)) for t in grid}
    fold = np.array([r["fold"] for r in recs]); T, N, F = (np.zeros(len(recs), int) for _ in range(3)); thrs = {}
    for f in (0, 1):
        tr, te = fold == f, fold != f
        best = max(grid, key=lambda t: (f1_from(*(x[tr] for x in per[t]))[0], -abs(t - D0_CONF)))
        thrs[1 - f] = best
        for X, Y in zip((T, N, F), per[best]):
            X[te] = Y[te]
    return (T, N, F), thrs, per


def ap_det(recs, sel):
    sc, ok, npos = [], [], 0
    for r in recs:
        c = sorted(sel(r), key=lambda x: -x["conf"]); gts = r["gts"]
        valid = [i for i, g in enumerate(gts) if g["text"]]; npos += len(valid); used = set()
        for x in c:
            I = [(iou(gts[g]["box"], x["box"]), g) for g in valid if g not in used]
            best = max(I, default=(0, -1))
            if best[0] > IOU_THR:
                used.add(best[1]); sc.append(x["conf"]); ok.append(1)
            elif any(iou(g["box"], x["box"]) > IOU_THR for g in gts if not g["text"]):
                continue
            else:
                sc.append(x["conf"]); ok.append(0)
    o = np.array(ok)[np.argsort(-np.array(sc))]
    tp = np.cumsum(o); prec = tp / np.arange(1, len(o) + 1); rcl = tp / max(1, npos)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return 100 * float(np.sum(np.diff(np.r_[0, rcl]) * prec))


def cand_feats(c):
    w, h = c["box"][2] - c["box"][0], c["box"][3] - c["box"][1]
    return [c["conf"], np.log(max(c["conf"], 1e-4)), c["seq"], c["minp"], c["lenp"], c["kpconf"],
            np.log(max(h, 1)), w / max(h, 1), float(bool(PLATE_RE.match(c["text"])))]


def utility_scoring(recs):
    """learned candidate scorers on s640 candidates (conf >= LOW), cross-fitted by image fold."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y, yl, owner = [], [], [], []
    for ri, r in enumerate(recs):
        valid = [g for g in r["gts"] if g["text"]]
        for c in r["views"]["s640"]:
            X.append(cand_feats(c)); owner.append(ri)
            y.append(int(any(iou(g["box"], c["box"]) > IOU_THR and c["text"] == g["text"] for g in valid)))
            yl.append(int(any(iou(g["box"], c["box"]) > IOU_THR for g in valid)))
    X, y, yl, owner = np.array(X), np.array(y), np.array(yl), np.array(owner)
    fold = np.array([r["fold"] for r in recs])[owner]
    LR = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    # baselines: raw det score; CLPRNet (Wu et al. 2025, eq.4) det conf x min char prob; det conf x sequence prob
    scores = {"det_conf": X[:, 0], "clprnet_minp": X[:, 0] * X[:, 3], "conf_x_seqp": X[:, 0] * np.exp(X[:, 2])}
    for name, mk, cols in (("lr_all", LR, slice(None)),
                           ("gbm_all", lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05), slice(None))):
        s = np.zeros(len(y))
        for f in (0, 1):
            m = mk().fit(X[fold == f][:, cols], y[fold == f]); s[fold != f] = m.predict_proba(X[fold != f][:, cols])[:, 1]
        scores[name] = s
    # factored calibration U = P(L|det feats) * P(R|L, rec feats), each fitted on the other fold
    DC, RC = [0, 1, 5, 6, 7], [2, 3, 4, 6, 8]
    s = np.zeros(len(y))
    for f in (0, 1):
        tr, te = fold == f, fold != f
        pl = LR().fit(X[tr][:, DC], yl[tr]).predict_proba(X[te][:, DC])[:, 1]
        trl = tr & (yl == 1)
        pr = LR().fit(X[trl][:, RC], y[trl]).predict_proba(X[te][:, RC])[:, 1] if len(set(y[trl])) > 1 else np.ones(te.sum())
        s[te] = pl * pr
    scores["factored"] = s
    idx = {}
    for ri in range(len(recs)):
        idx[ri] = np.where(owner == ri)[0]
    out = {}
    for name, s in scores.items():
        for ri, r in enumerate(recs):
            for c, j in zip(r["views"]["s640"], idx[ri]):
                c["_u"] = float(s[j])
        grid = sorted(set(np.quantile(s, np.linspace(0.5, 0.995, 60)).round(6)) | {0.3})
        out[name] = crossfit_thr(recs, lambda t: (lambda r: [c for c in r["views"]["s640"] if c["_u"] >= t]), grid)
    from sklearn.metrics import roc_auc_score
    def ece(p, t, nb=15):
        p = np.clip(p, 0, 1); b = np.minimum((p * nb).astype(int), nb - 1)
        return float(sum(abs(p[b == k].mean() - t[b == k].mean()) * (b == k).mean() for k in range(nb) if (b == k).any()))
    aucs = {k: dict(auc=float(roc_auc_score(y, v)), ece=ece(v, y)) for k, v in scores.items()}
    return out, aucs
CATS = ["ok", "rec_geom", "rec_hard", "loc_fail", "miss_lowconf", "miss_suppressed", "miss_view", "miss_none"]


def attribute(r):
    """mutually exclusive category per valid GT at D0 (s640, conf 0.3) + FP categories + oracle flags."""
    gts = r["gts"]; d0 = [c for c in r["views"]["s640"] if c["conf"] >= D0_CONF]
    tp, geo, _, _, I, valid = match_img(gts, d0)
    rows = []
    for g in valid:
        G = gts[g]; best = lambda cs: max((iou(G["box"], c["box"]) for c in cs), default=0.0)
        hit = lambda cs, ok_text=False: any(iou(G["box"], c["box"]) > IOU_THR and (not ok_text or c["text"] == G["text"]) for c in cs)
        allc = [c for v in VIEWS for c in r["views"][v]]
        if g in tp: cat = "ok"
        elif g in geo: cat = "rec_geom" if G["gt_read"] == G["text"] else "rec_hard"
        elif best(d0) > 0.3: cat = "loc_fail"
        elif hit(r["views"]["s640"]): cat = "miss_lowconf"
        elif hit(r["views"]["s640w"]): cat = "miss_suppressed"
        elif hit(allc): cat = "miss_view"
        else: cat = "miss_none"
        rows.append(dict(cat=cat, gt_ok=G["gt_read"] == G["text"], L=len(G["text"]),
                         loc640=hit(r["views"]["s640"]), e2e640=hit(r["views"]["s640"], True),
                         loc_all=hit(allc), e2e_all=hit(allc, True),
                         **{k: G[k] for k in ("bright", "lapvar", "h_px", "tilt")}))
    tpc = {c for c in range(len(d0)) if any(iou(gts[g]["box"], d0[c]["box"]) > IOU_THR and d0[c]["text"] == gts[g]["text"] for g in tp)}
    fps = []
    geo_c = {c: g for g, c in geo.items()}
    for c in range(len(d0)):
        if c in tpc:
            continue
        m = max((I[g, c] for g in range(len(gts))), default=0.0)
        mv = max((I[g, c] for g in valid), default=0.0)
        if mv <= IOU_THR and m > IOU_THR: continue  # ignored (unlabelled GT)
        if c in geo_c: k = "wrong_text"
        elif mv > IOU_THR: k = "duplicate"
        elif m > 0.3: k = "loose"
        else: k = "background"
        fps.append(dict(cat=k, conf=d0[c]["conf"], seq=d0[c]["seq"], legal=bool(PLATE_RE.match(d0[c]["text"]))))
    return rows, fps


def background_stats(recs):
    bg, pos = [], []
    for r in recs:
        valid = [g for g in r["gts"] if g["text"]]
        for c in r["views"]["s640"]:
            m = max((iou(g["box"], c["box"]) for g in r["gts"]), default=0.0)
            if m < 0.1: bg.append(c)
            elif any(iou(g["box"], c["box"]) > IOU_THR and c["text"] == g["text"] for g in valid): pos.append(c)
    q = lambda xs, f: [float(np.percentile([f(c) for c in xs], p)) for p in (10, 50, 90)] if xs else None
    out = dict(n_bg=len(bg), n_pos=len(pos))
    for nm, xs in (("bg", bg), ("bg_conf_ge_0.3", [c for c in bg if c["conf"] >= D0_CONF]), ("pos", pos)):
        out[nm] = dict(n=len(xs), legal_rate=float(np.mean([bool(PLATE_RE.match(c["text"])) for c in xs])) if xs else None,
                       seqprob_p10_50_90=q(xs, lambda c: np.exp(c["seq"])), conf_p10_50_90=q(xs, lambda c: c["conf"]))
    if bg and pos:
        from sklearn.metrics import roc_auc_score
        y = np.r_[np.zeros(len(bg)), np.ones(len(pos))]
        out["auc_bg_vs_pos"] = {k: float(roc_auc_score(y, [f(c) for c in bg + pos])) for k, f in
                                (("det_conf", lambda c: c["conf"]), ("rec_seq", lambda c: c["seq"]), ("rec_minp", lambda c: c["minp"]))}
    return out
UNIONS = {"s640+s1280": ["s640", "s1280"], "s640+gamma+clahe": ["s640", "gamma", "clahe"],
          "all7": VIEWS}


def groups(recs):
    g = {"ALL": lambda r: True}
    for ds in ("ccpd", "ccpd_deg", "crpd"):
        g[ds] = (lambda ds: lambda r: r["ds"] == ds)(ds)
    for m in sorted({r["mode"] for r in recs if r["mode"]}):
        g["deg/" + m] = (lambda m: lambda r: r["mode"] == m)(m)
    for s in sorted({r["sub"] for r in recs if r["ds"] == "crpd"}):
        g["crpd/" + s] = (lambda s: lambda r: r["ds"] == "crpd" and r["sub"] == s)(s)
    return {k: np.array([i for i, r in enumerate(recs) if f(r)]) for k, f in g.items()}


def cmd_report(a):
    out = os.path.join(a.out, "report.json")
    if os.path.exists(out):
        sys.exit(f"{out} exists: refusing to overwrite")
    D = pickle.load(open(os.path.join(a.out, "cands.pkl"), "rb")); recs = D["recs"]; t0 = time.time()
    G = groups(recs); R = dict(groups={k: int(len(v)) for k, v in G.items()})
    sel = {v: (lambda v: lambda t: (lambda r: [c for c in r["views"][v] if c["conf"] >= t]))(v) for v in VIEWS}
    sel.update({u: (lambda vs: lambda t: (lambda r: union(r, vs, t)))(vs) for u, vs in UNIONS.items()})
    base = counts(recs, sel["s640"](D0_CONF))
    ms = {v: np.array([r["ms"][v] for r in recs]) for v in VIEWS}
    det_res = {}
    for name, mk in sel.items():
        cf, thrs, per = crossfit_thr(recs, mk)
        at03 = per[min(GRID, key=lambda t: abs(t - D0_CONF))]
        vs = UNIONS.get(name, [name])
        lat = sum(ms[v] for v in vs)
        det_res[name] = {}
        for gk, ii in G.items():
            sl = lambda X: tuple(x[ii] for x in X)
            f03, p03, r03 = f1_from(*sl(at03)); fcf, pcf, rcf = f1_from(*sl(cf))
            det_res[name][gk] = dict(f1_at03=f03, p_at03=p03, r_at03=r03, f1_cf=fcf, p_cf=pcf, r_cf=rcf,
                                     diff_cf=fcf - f1_from(*sl(base))[0], ci_cf=boot_diff(sl(base), sl(cf), a.boot),
                                     ms=float(lat[ii].mean()))
        det_res[name]["_thr"] = {str(k): v for k, v in thrs.items()}
        det_res[name]["_curve"] = {f"{t:.2f}": dict(zip(("f1", "p", "r"), f1_from(*per[t]))) for t in GRID}
        det_res[name]["_ap06"] = {gk: ap_det([recs[i] for i in ii], mk(LOW)) for gk, ii in G.items() if gk in ("ALL", "ccpd_deg", "crpd")}
        print(f"{name} done {time.time() - t0:.0f}s", flush=True)
    R["det"] = det_res
    rows, fps = [], []
    for i, r in enumerate(recs):
        a_, b_ = attribute(r)
        for x in a_: x["i"] = i
        for x in b_: x["i"] = i
        rows += a_; fps += b_
    gi = {k: set(v.tolist()) for k, v in G.items()}
    R["attr"] = {k: dict(n=sum(1 for x in rows if x["i"] in s), **{c: sum(1 for x in rows if x["i"] in s and x["cat"] == c) for c in CATS})
                 for k, s in gi.items()}
    R["oracle"] = {k: {f: float(np.mean([x[f] for x in rows if x["i"] in s])) * 100 for f in
                       ("loc640", "e2e640", "loc_all", "e2e_all", "gt_ok")} for k, s in gi.items()}
    R["fp"] = {k: {c: sum(1 for x in fps if x["i"] in s and x["cat"] == c) for c in ("wrong_text", "duplicate", "loose", "background")}
               for k, s in gi.items()}
    R["fp_bg_legal_rate"] = float(np.mean([x["legal"] for x in fps if x["cat"] == "background"] or [np.nan]))
    hard = [x for x in rows if recs[x["i"]]["ds"] != "ccpd"]
    bins = dict(bright=[0, 60, 100, 150, 256], h_px=[0, 20, 30, 45, 70, 1e9], tilt=[0, 5, 10, 20, 91],
                lapvar=list(np.quantile([x["lapvar"] for x in hard], [0, .25, .5, .75, 1.0]) + [0, 0, 0, 0, 1e-3]), L=[7, 8, 9])
    R["strata"] = {}
    for f, b in bins.items():
        R["strata"][f] = []
        for lo, hi in zip(b[:-1], b[1:]):
            xs = [x for x in hard if lo <= x[f] < hi]
            R["strata"][f].append(dict(lo=float(lo), hi=float(hi), n=len(xs), **{c: len([x for x in xs if x["cat"] == c]) for c in CATS}))
    R["background"] = background_stats(recs)
    us, aucs = utility_scoring(recs); R["utility"] = {"auc_tp": aucs}
    for name, (cf, thrs, _) in us.items():
        R["utility"][name] = {"_thr": {str(k): float(v) for k, v in thrs.items()}}
        for gk, ii in G.items():
            sl = lambda X: tuple(x[ii] for x in X); dT = cf[0][ii] - base[0][ii]
            R["utility"][name][gk] = dict(f1=f1_from(*sl(cf))[0], diff=f1_from(*sl(cf))[0] - f1_from(*sl(base))[0],
                                          ci=boot_diff(sl(base), sl(cf), a.boot), tp_gain=int(dT[dT > 0].sum()),
                                          tp_loss=int(-dT[dT < 0].sum()), fp_change=int((cf[2][ii] - base[2][ii]).sum()))
    R["latency"] = dict(det_ms={v: float(ms[v].mean()) for v in VIEWS},
                        rec_ms_per_crop=float(sum(r["rec_ms"] for r in recs) / max(1, sum(r["n_rec"] for r in recs))))
    json.dump(R, open(out, "x", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"done {time.time() - t0:.0f}s -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--det", default="runs/det/det_main/weights/best.pt")
    ap.add_argument("--rec", default="outputs/rec/structlpr/struct_strong/best.pt")
    ap.add_argument("--ccpd-frac", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    (cmd_run if a.cmd == "run" else cmd_report)(a)


if __name__ == "__main__":
    main()
