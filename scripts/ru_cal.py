"""RU-Cal development experiments (clean dev only; detector and recognizers frozen; only light calibrators are fitted).

  cache:  re-run the frozen detector (640, conf 0.01, NMS 0.7, max_det 50) on the det_feasibility dev images and read every
          candidate with several frozen recognizers -> cands_multi.pkl (same images / degradations as det_feasibility.py).
  report: fair scorer comparison (fixed vs re-optimised thresholds, weighted sum, joint vs factored calibration),
          feature ablation, candidate-pool floors (latency budget), recognizer transfer with / without re-calibration,
          background-crop control across recognizers (mask on/off, CTC).
Leakage control: outer grouped 5-fold CV. CCPD groups = original image (its degraded copy is in the same group);
CRPD groups = filename prefix id (assumed scene/video id) -> leave-one-scene-out. Calibrators AND thresholds are chosen
with an inner 3-fold CV on the outer-train part only. Bootstrap resamples groups (original image), not candidates.
Writes only under --out and refuses to overwrite.
  python scripts/ru_cal.py cache  --out outputs/analysis/ru_cal_20261124
  python scripts/ru_cal.py report --out outputs/analysis/ru_cal_20261124
"""
import argparse, json, os, pickle, re, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from lpr.common import imread, rectify, PLATE_W, PLATE_H, CHARS
from lpr.models import CTC_KINDS
from eval_e2e import load_images, load_rec, to_tensor, iou, greedy_match, MARGIN, IOU_THR
from corner_unc_dev import degrade_full, read_gts, h32
from det_feasibility import parse, rec_batch, PLATE_RE, LOW, D0_CONF

RECS = {"struct": "outputs/rec/structlpr/struct_strong/best.pt",
        "struct_s1": "outputs/rec/structlpr/struct_strong_s1/best.pt",
        "nolen": "outputs/rec/structlpr-nolen/abl_nolen/best.pt",
        "nomask": "outputs/rec/structlpr-nomask/abl_nomask/best.pt",
        "ctc": "outputs/rec/ctc/ctc_strong/best.pt",
        "boxtrain": "outputs/rec/structlpr/boxtrain_strong/best.pt"}
BOX_RECS = {"boxtrain"}  # trained on axis-aligned box crops: read the box crop, not the corner-rectified one
SETS = [("ccpd", "data/ccpd_prep", False), ("ccpd_deg", "data/ccpd_prep", True), ("crpd", "data/crpd_prep", False)]
# one-time confirmation of the frozen method (exposed official test + CLPD); the sealed CCPD holdout is never read here
TEST_SETS = [("crpd_test", "data/crpd_prep", False), ("clpd", "external/CLPD", False), ("ccpd_test", "data/ccpd_prep", False)]


def load_clpd(root):
    """CLPD rows as cache items: (path, gt box from the 4 corners, subset, text); one labelled plate per image."""
    from eval_clpd import read_csv
    rows, _, _ = read_csv(root)
    return [(p, [float(v) for v in (*pts.min(0), *pts.max(0))], "clpd", lab) for p, pts, lab in rows if p]


HOLDOUT_TSV = "data/clean/ccpd/holdout.tsv"  # sealed; read only by `cache --split holdout` (docs/holdout_runlist_20261127.md)


def load_holdout(tsv, data_root="data"):
    """CCPD holdout rows as cache items: (path, gt box from the file name, subset, text); one plate per image."""
    from lpr.common import parse_ccpd_name
    out = []
    for line in open(tsv, encoding="utf-8"):
        rel = line.rstrip("\n").split("\t")[0]
        if not rel:
            continue
        sub = rel.split("/")[0]; pth = os.path.join(data_root, "ccpd2020/CCPD2020" if sub == "ccpd_green" else "ccpd2019/CCPD2019", rel)
        m = parse_ccpd_name(rel)
        out.append((pth, [float(v) for v in m["bbox"]], sub, m["text"]))
    return out


def read_ctc(m, dev, crops):
    res = []
    for s in range(0, len(crops), 128):
        with torch.no_grad():
            lp = m(to_tensor(crops[s:s + 128], dev)).float().log_softmax(-1)
        mx, am = lp.max(-1)
        for i in range(len(am)):
            txt, prev, ps = [], 0, []
            for t, j in enumerate(am[i].tolist()):
                if j != prev and j != 0:
                    txt.append(CHARS[j]); ps.append(float(mx[i, t].exp()))
                prev = j
            res.append(dict(text="".join(txt), seq=float(mx[i].sum()), minp=min(ps) if ps else 0.0, lenp=1.0))
    return res


def cmd_cache(a):
    from ultralytics import YOLO
    out = os.path.join(a.out, "cands_multi.pkl")
    if os.path.exists(out):
        sys.exit(f"{out} exists: refusing to overwrite")
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    det = YOLO(a.det)
    want = a.recs.split(",") if a.recs else list(RECS)
    models = {k: load_rec(RECS[k], dev) for k in want if os.path.exists(RECS[k])}
    assert "struct" in models, "the struct recognizer is the reference for every report section"
    print("recognizers:", {k: v[1] for k, v in models.items()}, flush=True)
    read = lambda m, kind, crops: (read_ctc(m, dev, crops) if kind in CTC_KINDS else rec_batch(m, dev, crops)) if crops else []
    warmup_image = getattr(a, "warmup_image", None)
    if warmup_image is None:
        warmup_image = load_images(SETS[0][1], "dev")[0][0]
    warm = imread(warmup_image)  # warm-up only (no labels read)
    for _ in range(3):
        det.predict(warm, imgsz=640, conf=LOW, verbose=False)
        wc = [rectify(warm, np.float32([[0, 0], [99, 0], [99, 30], [0, 30]]), PLATE_W, PLATE_H, MARGIN)]
        for m, kind in models.values():
            read(m, kind, wc)
    recs, t0 = [], time.time()
    sets = SETS if a.split == "dev" else ([("ccpd_holdout", a.holdout_tsv, False)] if a.split == "holdout" else
                                          [s_ for s_ in TEST_SETS if not a.sets or s_[0] in a.sets.split(",")])
    for tag, prep, deg in sets:
        items = load_images(prep, "dev") if a.split == "dev" else (load_clpd(prep) if tag == "clpd" else
                 (load_holdout(prep) if tag == "ccpd_holdout" else load_images(prep, "test")))
        if tag == "ccpd":  # same subsample as det_feasibility (the degraded copy uses the full CCPD dev)
            items = [it for it in items if h32("sub/" + os.path.basename(it[0])) % 1000 < a.ccpd_frac * 1000]
        if tag == "ccpd_test":  # fixed 20% filename-hash subsample of the 157k official (exposed) test images
            items = [it for it in items if h32("test/" + os.path.basename(it[0])) % 5 == 0]
        if a.limit:
            items = items[: a.limit]
        for k, (path, lab, sub, texts) in enumerate(items):
            fn = os.path.basename(path); img = imread(path); mode = None
            if deg:
                img, mode = degrade_full(img, fn)
            H, W = img.shape[:2]
            gts = read_gts(lab, texts, W, H) if tag not in ("clpd", "ccpd_holdout") else [dict(box=lab, text=texts, corners=None)]
            for g in gts:
                g.pop("corners")
            sync(); t = time.perf_counter()
            cands = parse(det.predict(img, imgsz=640, conf=LOW, iou=0.7, max_det=50, verbose=False)[0])
            sync(); det_ms = 1000 * (time.perf_counter() - t); t = time.perf_counter()
            crops = [rectify(img, c["kp"], PLATE_W, PLATE_H, MARGIN) for c in cands]
            bcrops = [rectify(img, np.float32([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]), PLATE_W, PLATE_H, MARGIN)
                      for b in (c["box"] for c in cands)] if BOX_RECS & set(models) else []
            rect_ms = 1000 * (time.perf_counter() - t); rms = {}
            for c in cands:
                c.pop("kp"); c["r"] = {}
            for rk, (m, kind) in models.items():
                sync(); t = time.perf_counter(); rr = read(m, kind, bcrops if rk in BOX_RECS else crops); sync()
                rms[rk] = 1000 * (time.perf_counter() - t)
                for c, r in zip(cands, rr):
                    c["r"][rk] = r
            recs.append(dict(ds=tag, fn=fn, sub=sub, mode=mode, gts=gts, cands=cands, det_ms=det_ms,
                             rect_ms=rect_ms, rec_ms=rms))
            if k % 500 == 0:
                print(f"[{tag}] {k}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    pickle.dump(dict(det=a.det, box_recs=sorted(BOX_RECS & set(models)), recs_paths={k: RECS[k] for k in models}, created=time.strftime("%Y-%m-%d %H:%M:%S"),
                     recs=recs), open(out, "xb"))
    print(f"saved {len(recs)} images -> {out} ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------------------------------------ report helpers
def feats(c, o):
    w, h = c["box"][2] - c["box"][0], c["box"][3] - c["box"][1]
    return [c["conf"], np.log(max(c["conf"], 1e-4)), o["seq"], o["minp"], o["lenp"], c["kpconf"],
            np.log(max(h, 1)), w / max(h, 1), float(bool(PLATE_RE.match(o["text"])))]
FNAMES = ["conf", "logconf", "seq", "minp", "lenp", "kpconf", "logh", "aspect", "legal"]
FG = {"det": [0, 1], "char": [2, 3], "len": [4], "geom": [5, 6, 7], "legal": [8]}
DC, RC = [0, 1, 5, 6, 7], [2, 3, 4, 6, 8]   # P(D|z) uses detector+geometry, P(R|D,z) uses recognizer+size+format


def table(recs, rk):
    """candidate rows for recognizer rk: X, yD (IoU>thr with a labelled GT), yDR (and exact text), owner image,
    per-image match structure P (tp pairs, ignored flags) for the eval_e2e counting rules."""
    X, yD, yDR, own, P = [], [], [], [], []
    for i, r in enumerate(recs):
        gts = r["gts"]; valid = [g for g, G in enumerate(gts) if G["text"]]
        p = dict(idx=[], tp=[], ign=[], n=len(valid))
        for c in r["cands"]:
            o = c["r"][rk]; I = [iou(G["box"], c["box"]) for G in gts]
            m = [g for g in valid if I[g] > IOU_THR]
            X.append(feats(c, o)); own.append(i); yD.append(int(bool(m)))
            ok = [(I[g], g) for g in m if gts[g]["text"] == o["text"]]
            yDR.append(int(bool(ok)))
            p["idx"].append(len(X) - 1); p["tp"].append(ok)
            p["ign"].append(int(not m and any(I[g] > IOU_THR for g in range(len(gts)) if not gts[g]["text"])))
        p["idx"] = np.array(p["idx"], int); p["ign"] = np.array(p["ign"], int); P.append(p)
    return np.array(X, float), np.array(yD), np.array(yDR), np.array(own), P


def counts(P, s, t, ii):
    """kept = candidates with score >= t; eval_e2e rules (greedy one-to-one IoU matching, exact text)."""
    T = np.zeros(len(ii), int); N = np.zeros(len(ii), int); F = np.zeros(len(ii), int)
    for k, i in enumerate(ii):
        p = P[i]; N[k] = p["n"]
        if not len(p["idx"]):
            continue
        keep = np.nonzero(s[p["idx"]] >= t)[0]
        if not len(keep):
            continue
        pairs = [(v, g, q) for q in keep for v, g in p["tp"][q]]
        tp = len(greedy_match(pairs)) if pairs else 0
        T[k] = tp; F[k] = len(keep) - tp - int(p["ign"][keep].sum())
    return T, N, F


f1v = lambda T, N, F: 100 * 2 * T / np.maximum(1, N + T + F)
f1s = lambda T, N, F: (float(f1v(T.sum(), N.sum(), F.sum())), 100 * T.sum() / max(1, T.sum() + F.sum()), 100 * T.sum() / max(1, N.sum()))


def boot(cl, A, B, n, seed=0):
    """paired cluster bootstrap of F1(B) - F1(A); cl = cluster id per image."""
    C = int(cl.max()) + 1
    agg = lambda X: np.stack([np.bincount(cl, X[j].astype(float), C) for j in range(3)], 1)
    a, b = agg(A), agg(B); rng = np.random.default_rng(seed); d = []
    for s in range(0, n, 250):
        W = rng.multinomial(C, np.full(C, 1.0 / C), size=min(250, n - s)).astype(float)
        d.append(f1v(*(W @ b).T) - f1v(*(W @ a).T))
    d = np.concatenate(d)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def lr():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))


class Const:
    def fit(self, X, y):
        self.p = float(np.mean(y)) if len(y) else 0.5; return self
    def predict_proba(self, X):
        return np.c_[np.full(len(X), 1 - self.p), np.full(len(X), self.p)]


def fit_lr(X, y, cols):
    if not cols or len(set(y)) < 2:
        return lambda Z: Const().fit(None, y).predict_proba(Z)[:, 1]
    m = lr().fit(X[:, cols], y); return lambda Z: m.predict_proba(Z[:, cols])[:, 1]


def factored(dc=DC, rc=RC, parts=False):
    def fit(X, yD, yDR):
        pd_ = fit_lr(X, yD, dc); sel = yD == 1
        pr_ = fit_lr(X[sel], yDR[sel], rc)
        return (lambda Z: (pd_(Z), pr_(Z))) if parts else (lambda Z: pd_(Z) * pr_(Z))
    return fit


def joint_lr(cols=None):
    cols = list(range(len(FNAMES))) if cols is None else cols
    return lambda X, yD, yDR: fit_lr(X, yDR, cols)


def joint_gbm(X, yD, yDR):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0).fit(X, yDR)
    return lambda Z: m.predict_proba(Z)[:, 1]
class Method:
    """kind: 'fixed' (score fn, fixed thr), 'score' (score fn per param, thr [and param] selected on outer-train),
    'fit' (calibrator fitted on outer-train, thr selected by inner CV on outer-train)."""
    def __init__(self, kind, fn, thr=D0_CONF, params=(None,), floor=None):
        self.kind, self.fn, self.thr, self.params, self.floor = kind, fn, thr, params, floor


def grid_of(s):
    return np.unique(np.r_[np.quantile(s, np.linspace(0.2, 0.999, 60)), D0_CONF].round(6))


FINE = False  # supp: exact sweep over every distinct score instead of the 60-quantile grid


def sweep(P, s, ii):
    """exact threshold sweep: every distinct positive score in images ii is a threshold. Per image, (T, F) are
    precomputed for keeping its top-k candidates (ties kept together by the s >= t rule), then each threshold only
    needs the per-image count k. Returns thresholds (desc) and total T, N, F per threshold."""
    loc, Tk, Fk, base, sc = [], [], [], [], []
    N = 0
    for j, i in enumerate(ii):
        p = P[i]; N += p["n"]; idx = p["idx"]; base.append(len(Tk))
        o = np.argsort(-s[idx], kind="stable"); Tk.append(0); Fk.append(0)
        for k in range(1, len(idx) + 1):
            keep = o[:k]; pairs = [(v, g, q) for q in keep for v, g in p["tp"][q]]
            tp = len(greedy_match(pairs)) if pairs else 0
            Tk.append(tp); Fk.append(k - tp - int(p["ign"][keep].sum()))
        loc += [j] * len(idx); sc.append(s[idx])
    loc, Tk, Fk, base = np.array(loc, int), np.array(Tk), np.array(Fk), np.array(base, int)
    sc = np.concatenate(sc) if sc else np.zeros(0)
    th = np.unique(sc[sc > 0])[::-1]
    T, F = np.zeros(len(th), int), np.zeros(len(th), int)
    for m, t in enumerate(th):
        k = np.bincount(loc[sc >= t], minlength=len(ii)); T[m] = Tk[base + k].sum(); F[m] = Fk[base + k].sum()
    return th, T, np.full(len(th), N), F


def best_thr(P, s, ii, extra=()):
    if FINE:
        th, T, N, F = sweep(P, s, ii); f = f1v(T, N, F)
        k = max(range(len(th)), key=lambda j: (f[j], th[j])); return float(f[k]), float(th[k])
    g = grid_of(s[np.concatenate([P[i]["idx"] for i in ii])])
    sc = [(f1s(*counts(P, s, t, ii))[0], t) for t in g]
    return max(sc)


def run_method(M, Xf, yDf, yDRf, Pf, Xe, Pe, own, ofold, ifold, sub=None):
    """nested grouped CV. Fit side (Xf, labels, Pf) and eval side (Xe, Pe) share candidate rows; they differ only in
    the no-recalibration transfer setting. Returns per-image (T,N,F), assembled out-of-fold scores, chosen params.
    sub: optional per-image bool mask restricting the outer-train images (learning curve); test folds stay complete.
    kind 'fitsel': M.params = ((name, fit_fn), ...); the variant is chosen by inner CV F1 on outer-train only."""
    nimg = len(Pe); T, N, F = (np.zeros(nimg, int) for _ in range(3)); S = np.zeros(len(Xe)); chosen = []
    cf = ofold[own]
    flo = (lambda X, s: s * (X[:, 0] >= M.floor)) if M.floor else (lambda X, s: s)
    for k in range(int(ofold.max()) + 1):
        te_i = np.nonzero(ofold == k)[0]; tr_i = np.nonzero(ofold != k)[0]; trc, tec = cf != k, cf == k
        if sub is not None:
            tr_i = tr_i[sub[tr_i]]; trc = trc & sub[own]
        if M.kind == "fitsel":
            best = None; ci = ifold[own]
            for nm, fn in M.params:
                s_in = np.zeros(len(Xf))
                for j in range(int(ifold.max()) + 1):
                    fit_m = trc & (ci != j); app = trc & (ci == j)
                    s_in[app] = fn(Xf[fit_m], yDf[fit_m], yDRf[fit_m])(Xf[app])
                f, t = best_thr(Pf, flo(Xf, s_in), tr_i)
                if best is None or f > best[0]:
                    best = (f, t, nm, fn)
            _, t, prm, fn = best
            pred = fn(Xf[trc], yDf[trc], yDRf[trc]); s = np.zeros(len(Xe)); s[tec] = pred(Xe[tec]); s = flo(Xe, s)
        elif M.kind == "fixed":
            s = flo(Xe, M.fn(Xe)); t, prm = M.thr, None
        elif M.kind == "score":
            f, t, prm = max((best_thr(Pf, flo(Xf, M.fn(Xf, p)), tr_i) + (p,) for p in M.params),
                            key=lambda x: (x[0], x[1]))
            s = flo(Xe, M.fn(Xe, prm))
        else:
            s_in = np.zeros(len(Xf)); ci = ifold[own]
            for j in range(int(ifold.max()) + 1):
                fit_m = trc & (ci != j); app = trc & (ci == j)
                s_in[app] = M.fn(Xf[fit_m], yDf[fit_m], yDRf[fit_m])(Xf[app])
            f, t = best_thr(Pf, flo(Xf, s_in), tr_i)
            pred = M.fn(Xf[trc], yDf[trc], yDRf[trc]); s = np.zeros(len(Xe)); s[tec] = pred(Xe[tec]); s = flo(Xe, s)
            prm = None
        S[tec] = s[tec]
        T[te_i], N[te_i], F[te_i] = counts(Pe, s, t, te_i); chosen.append(dict(fold=k, thr=float(t), param=prm))
    return (T, N, F), S, chosen


def calib_metrics(p, y):
    from sklearn.metrics import average_precision_score, roc_auc_score
    p = np.clip(p, 1e-6, 1 - 1e-6); b = np.minimum((p * 15).astype(int), 14)
    ece = sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(15) if (b == k).any())
    return dict(ece=float(ece), brier=float(np.mean((p - y) ** 2)), nll=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
                pr_auc=float(average_precision_score(y, p)), roc_auc=float(roc_auc_score(y, p)))


def op_points(P, S, ii, fp_budget, p_floor):
    """test-side sweep (identical for every method): max F1, recall at FP <= budget, recall at precision >= floor."""
    pts = []
    for t in grid_of(S[np.concatenate([P[i]["idx"] for i in ii])]):
        T, N, F = counts(P, S, t, ii); f, p, r = f1s(T, N, F); pts.append((float(t), f, p, r, int(F.sum())))
    return dict(max_f1=max(x[1] for x in pts),
                r_at_fp=max([x[3] for x in pts if x[4] <= fp_budget] or [0.0]),
                r_at_p=max([x[3] for x in pts if x[2] >= p_floor] or [0.0]), curve=pts)
conf_s = lambda X, p=None: X[:, 0]
clpr_s = lambda X, p=None: X[:, 0] * X[:, 3]          # Wu et al. (CLPRNet) eq.4: det conf x min char prob
seqp_s = lambda X, p=None: X[:, 0] * np.exp(X[:, 2])
wsum_s = lambda X, a: a * X[:, 0] + (1 - a) * np.exp(X[:, 2])
ALPHAS = tuple(np.round(np.arange(0.1, 1.0, 0.1), 1))


def main_methods():
    return {"det_fixed": Method("fixed", conf_s), "det_opt": Method("score", conf_s),
            "clpr_fixed": Method("fixed", clpr_s), "clpr_opt": Method("score", clpr_s),
            "seqprod_opt": Method("score", seqp_s), "wsum_opt": Method("score", wsum_s, params=ALPHAS),
            "joint_lr": Method("fit", joint_lr()), "joint_gbm": Method("fit", joint_gbm), "factored": Method("fit", factored())}


def folds(recs):
    scene = lambda fn: re.match(r"(?:single|double|multi)_(\d+)_", fn).group(1)
    scenes = sorted({scene(r["fn"]) for r in recs if r["ds"] == "crpd"})
    key = [("ccpd/" + r["fn"]) if r["ds"] != "crpd" else ("crpd/" + r["fn"]) for r in recs]
    of = np.array([h32("ru/" + r["fn"]) % 5 if r["ds"] != "crpd" else scenes.index(scene(r["fn"])) % 5 for r in recs])
    inf = np.array([h32("inner/" + k) % 3 for k in key])
    uk = {k: i for i, k in enumerate(sorted(set(key)))}
    return of, inf, np.array([uk[k] for k in key]), scenes


def summarize(res, base, G, cl, nboot, vs=()):
    out = {}
    for gk, ii in G.items():
        sl = lambda X: tuple(x[ii] for x in X); f, p, r = f1s(*sl(res))
        dT = res[0][ii] - base[0][ii]
        out[gk] = dict(f1=f, p=p, r=r, diff=f - f1s(*sl(base))[0], ci=boot(cl[ii], sl(base), sl(res), nboot),
                       fixed=int(dT[dT > 0].sum()), broken=int(-dT[dT < 0].sum()),
                       fp_change=int((res[2][ii] - base[2][ii]).sum()))
        for nm, other in vs:
            out[gk]["ci_vs_" + nm] = boot(cl[ii], sl(other), sl(res), nboot)
            out[gk]["diff_vs_" + nm] = f - f1s(*sl(other))[0]
    return out
def cmd_report(a):
    out = os.path.join(a.out, "report.json")
    if os.path.exists(out):
        sys.exit(f"{out} exists: refusing to overwrite")
    D = pickle.load(open(os.path.join(a.out, "cands_multi.pkl"), "rb")); recs = D["recs"]; t0 = time.time()
    rks = [k for k in RECS if k in recs[0]["cands"][0]["r"]] if any(r["cands"] for r in recs) else list(D["recs_paths"])
    of, inf, cl, scenes = folds(recs)
    G = {"ALL": np.arange(len(recs))}
    for ds in ("ccpd", "ccpd_deg", "crpd"):
        G[ds] = np.array([i for i, r in enumerate(recs) if r["ds"] == ds])
    R = dict(n_img={k: int(len(v)) for k, v in G.items()}, crpd_scenes=scenes,
             fold_sizes=np.bincount(of).tolist(), n_boot=a.boot)
    tab = {rk: table(recs, rk) for rk in rks}
    X, yD, yDR, own, P = tab["struct"]
    R["n_cand"] = int(len(X)); R["pos_rate"] = dict(D=float(yD.mean()), DR=float(yDR.mean()))
    run = lambda M, rk="struct", fit_rk=None: run_method(M, *tab[fit_rk or rk][:3], tab[fit_rk or rk][4],
                                                       tab[rk][0], tab[rk][4], own, of, inf)
    # ---- 1. fair comparison (struct)
    MM = main_methods(); res, S, ch = {}, {}, {}
    for nm, M in MM.items():
        res[nm], S[nm], ch[nm] = run(M); print(f"{nm} {f1s(*res[nm])[0]:.2f} {time.time() - t0:.0f}s", flush=True)
    base = res["det_fixed"]
    vs = [(k, res[k]) for k in ("det_opt", "clpr_opt", "wsum_opt", "joint_lr", "joint_gbm")]
    R["fair"] = {nm: dict(summary=summarize(res[nm], base, G, cl, a.boot, vs if nm == "factored" else ()),
                          chosen=ch[nm]) for nm in MM}
    R["op_points"] = {}
    for gk in ("ALL", "ccpd_deg", "crpd"):
        ii = G[gk]; _, pb, _ = f1s(*(x[ii] for x in base)); fpb = int(base[2][ii].sum())
        R["op_points"][gk] = dict(fp_budget=fpb, p_floor=pb)
        for nm in MM:
            if nm.endswith("_fixed"):
                continue
            R["op_points"][gk][nm] = op_points(P, S[nm], ii, fpb, pb)
    R["calib"] = {nm: calib_metrics(S[nm], yDR) for nm in MM if not nm.endswith("_fixed")}
    parts_d, parts_r = np.zeros(len(X)), np.zeros(len(X)); cf = of[own]
    for k in range(5):
        pdr = factored(parts=True)(X[cf != k], yD[cf != k], yDR[cf != k])(X[cf == k])
        parts_d[cf == k], parts_r[cf == k] = pdr
    R["calib"]["factored_P(D)_vs_yD"] = calib_metrics(parts_d, yD)
    R["calib"]["factored_P(R|D)_vs_yDR_on_D"] = calib_metrics(parts_r[yD == 1], yDR[yD == 1])
    # ---- 2. feature ablation (factored, struct)
    R["ablation"] = {}
    for g, cols in FG.items():
        M = Method("fit", factored([c for c in DC if c not in cols], [c for c in RC if c not in cols]))
        r_, _, _ = run(M)
        R["ablation"]["-" + g] = summarize(r_, base, G, cl, a.boot, [("factored", res["factored"])])
        print(f"abl -{g} {f1s(*r_)[0]:.2f} {time.time() - t0:.0f}s", flush=True)
    # ---- 3. candidate-pool floors + latency
    ncand = sum(len(r["cands"]) for r in recs)
    lat = dict(det_ms=float(np.mean([r["det_ms"] for r in recs])),
               rect_ms_per_crop=float(sum(r["rect_ms"] for r in recs) / max(1, ncand)),
               rec_ms_per_crop={rk: float(sum(r["rec_ms"][rk] for r in recs) / max(1, ncand)) for rk in rks})
    pred = factored()(X, yD, yDR); t = time.perf_counter(); pred(X); lat["calib_ms_per_cand"] = 1000 * (time.perf_counter() - t) / len(X)
    crops = lambda fl: float(np.mean([sum(c["conf"] >= fl for c in r["cands"]) for r in recs]))
    def cost(n):
        return lat["det_ms"] + n * (lat["rect_ms_per_crop"] + lat["rec_ms_per_crop"]["struct"] + lat["calib_ms_per_cand"])
    R["floors"] = {}
    for fl in (LOW, 0.05, 0.1, 0.2):
        r_ = res["factored"] if fl == LOW else run(Method("fit", factored(), floor=fl))[0]
        R["floors"][f"{fl:g}"] = dict(crops_per_img=crops(fl), ms_per_img=cost(crops(fl)),
                                     summary=summarize(r_, base, G, cl, a.boot, [("det_opt", res["det_opt"])]))
    R["floors"]["det_fixed"] = dict(crops_per_img=crops(D0_CONF), ms_per_img=cost(crops(D0_CONF)))
    dt = np.mean([c["thr"] for c in ch["det_opt"]])
    R["floors"]["det_opt"] = dict(mean_thr=float(dt), crops_per_img=crops(dt), ms_per_img=cost(crops(dt)))
    R["latency"] = lat
    print(f"floors done {time.time() - t0:.0f}s", flush=True)
    # ---- 4. recognizer transfer (re-calibrated vs calibrator+threshold fitted on struct) and background control
    R["transfer"], R["background"] = {}, {}
    bgm = np.array([max((iou(g["box"], c["box"]) for g in r["gts"]), default=0.0) < 0.1
                    for r in recs for c in r["cands"]])
    def accepted(Sx, chx):
        thr = np.array([c["thr"] for c in chx])[cf]; return Sx >= thr
    for rk in rks:
        Xr, yDr, yDRr = tab[rk][:3]
        if rk == "struct":
            tr_res = {k: (res[k], S[k], ch[k]) for k in ("det_fixed", "clpr_opt", "joint_lr", "factored")}
        else:
            tr_res = {k: run(MM[k], rk) for k in ("det_fixed", "clpr_opt", "joint_lr", "factored")}
            tr_res["factored_norecal"] = run(MM["factored"], rk, fit_rk="struct")
        b0 = tr_res["det_fixed"][0]
        R["transfer"][rk] = {k: summarize(v[0], b0, G, cl, a.boot) for k, v in tr_res.items()}
        R["transfer"][rk]["_vs_struct_det_fixed"] = summarize(tr_res["factored"][0], base, G, cl, a.boot)
        legal = Xr[:, 8] == 1; pos = yDRr == 1
        from sklearn.metrics import roc_auc_score
        y = np.r_[np.zeros(bgm.sum()), np.ones(pos.sum())]
        auc = lambda col: float(roc_auc_score(y, np.r_[Xr[bgm, col], Xr[pos, col]]))
        q = lambda m: [float(np.percentile(np.exp(Xr[m, 2]), p)) for p in (10, 50, 90)] if m.any() else None
        hi = bgm & (Xr[:, 0] >= D0_CONF)
        R["background"][rk] = dict(
            n_bg=int(bgm.sum()), n_bg_conf03=int(hi.sum()), n_pos=int(pos.sum()),
            legal_bg=float(legal[bgm].mean()), legal_bg_conf03=float(legal[hi].mean()) if hi.any() else None,
            legal_pos=float(legal[pos].mean()), seqprob_bg=q(bgm), seqprob_bg_conf03=q(hi), seqprob_pos=q(pos),
            auc_bg_vs_pos=dict(conf=auc(0), seq=auc(2), minp=auc(3)),
            accepted_bg={k: int((accepted(v[1], v[2]) & bgm).sum()) for k, v in tr_res.items() if k != "det_fixed"}
            | {"det_fixed": int(hi.sum())})
        print(f"transfer {rk} {time.time() - t0:.0f}s", flush=True)
    R["iou_bins"] = iou_bins(recs, rks)
    R["consistency"] = dict(det_fixed_f1=f1s(*base)[0], note="should match det_feasibility D0 (s640, conf 0.3)")
    json.dump(R, open(out, "x", encoding="utf-8"), indent=1, ensure_ascii=False)
    plot_pr(R, os.path.join(a.out, "pr.png"))
    print(f"done {time.time() - t0:.0f}s -> {out}")


IOU_EDGES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001)


def iou_bins(recs, rks):
    """VSNet-style readability curve: every candidate is assigned to its best-overlapping labelled GT; per IoU bin,
    fraction of candidates whose text equals that GT exactly, and mean det conf / sequence prob (no threshold)."""
    out = {}
    for ds in ("ALL", "ccpd", "ccpd_deg", "crpd"):
        rows = []
        for r in recs:
            if ds != "ALL" and r["ds"] != ds:
                continue
            gts = [g for g in r["gts"] if g["text"]]
            for c in r["cands"]:
                if not gts:
                    continue
                v, g = max(((iou(G["box"], c["box"]), G) for G in gts), key=lambda t: t[0])
                rows.append((v, c["conf"], {rk: (c["r"][rk]["text"] == g["text"], c["r"][rk]["seq"]) for rk in rks}))
        bins = []
        for lo, hi in zip(IOU_EDGES[:-1], IOU_EDGES[1:]):
            sel = [x for x in rows if lo <= x[0] < hi]
            bins.append(dict(lo=lo, hi=min(hi, 1.0), n=len(sel),
                             det_conf=float(np.mean([x[1] for x in sel])) if sel else None,
                             read={rk: float(np.mean([x[2][rk][0] for x in sel])) if sel else None for rk in rks},
                             seqprob={rk: float(np.mean([np.exp(x[2][rk][1]) for x in sel])) if sel else None for rk in rks}))
        out[ds] = bins
    return out


def plot_pr(R, path):
    import matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, gk in zip(axs, ("ALL", "ccpd_deg", "crpd")):
        for nm, v in R["op_points"][gk].items():
            if isinstance(v, dict) and "curve" in v:
                c = sorted(v["curve"], key=lambda x: x[3])
                ax.plot([x[3] for x in c], [x[2] for x in c], label=nm, lw=1.2)
        ax.axhline(R["op_points"][gk]["p_floor"], ls=":", c="gray"); ax.set_title(gk)
        ax.set_xlabel("recall (%)"); ax.set_ylabel("precision (%)")
        lo = min(x[3] for v in R["op_points"][gk].values() if isinstance(v, dict) and "curve" in v for x in v["curve"])
        ax.set_xlim(max(lo, 70), 100); ax.set_ylim(70, 100.5)
    axs[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(path, dpi=130)


def cmd_supp(a):
    """Supplement to `report` (separate output dir, cache read from --cache): (1) the main comparison re-run with an
    exact threshold sweep (report used a 60-quantile grid); (2) feature-set selection inside the inner CV (the
    report's -len ablation was read off the outer folds, so adopting it there would be selection on evaluation folds);
    (3) exact-sweep operating points; (4) learning curve on outer-train subsets (joint vs factored with few labels);
    (5) factored vs joint paired CIs for every cached recognizer."""
    global FINE
    FINE = True
    os.makedirs(a.out, exist_ok=True); out = os.path.join(a.out, "supp.json")
    if os.path.exists(out):
        sys.exit(f"{out} exists: refusing to overwrite")
    D = pickle.load(open(os.path.join(a.cache or a.out, "cands_multi.pkl"), "rb")); recs = D["recs"]; t0 = time.time()
    rks = [k for k in RECS if k in recs[0]["cands"][0]["r"]]
    of, inf, cl, scenes = folds(recs)
    G = {"ALL": np.arange(len(recs))}
    for ds in ("ccpd", "ccpd_deg", "crpd"):
        G[ds] = np.array([i for i, r in enumerate(recs) if r["ds"] == ds])
    tab = {rk: table(recs, rk) for rk in rks}
    X, yD, yDR, own, P = tab["struct"]
    run = lambda M, rk="struct", sub=None: run_method(M, *tab[rk][:3], tab[rk][4], tab[rk][0], tab[rk][4], own, of, inf, sub=sub)
    nl = lambda cols: [c for c in cols if c != 4]
    ALLC = list(range(len(FNAMES)))
    fac_nl, jnt_nl = factored(nl(DC), nl(RC)), joint_lr(nl(ALLC))
    MM = main_methods()
    MM.update(factored_nolen=Method("fit", fac_nl), joint_lr_nolen=Method("fit", jnt_nl),
              factored_sel=Method("fitsel", None, params=(("full", factored()), ("nolen", fac_nl))),
              joint_lr_sel=Method("fitsel", None, params=(("full", joint_lr()), ("nolen", jnt_nl))))
    R = dict(cache=D.get("det"), recs=rks, n_img={k: int(len(v)) for k, v in G.items()}, n_boot=a.boot,
             threshold_search="exact sweep over all distinct positive scores (outer-train for selection)")
    res, S, ch = {}, {}, {}
    for nm, M in MM.items():
        res[nm], S[nm], ch[nm] = run(M); print(f"{nm} {f1s(*res[nm])[0]:.2f} {time.time() - t0:.0f}s", flush=True)
    base = res["det_fixed"]
    refs = ("det_opt", "clpr_opt", "wsum_opt", "joint_lr", "joint_gbm", "joint_lr_nolen", "joint_lr_sel")
    R["fair"] = {}
    for nm in MM:
        vs = [(k, res[k]) for k in refs if k != nm] if nm.startswith("factored") or nm.startswith("joint") else ()
        R["fair"][nm] = dict(summary=summarize(res[nm], base, G, cl, a.boot, vs), chosen=ch[nm])
    R["op_points"] = {}
    for gk in ("ALL", "ccpd_deg", "crpd"):
        ii = G[gk]; _, pb, _ = f1s(*(x[ii] for x in base)); fpb = int(base[2][ii].sum())
        R["op_points"][gk] = dict(fp_budget=fpb, p_floor=pb)
        for nm in MM:
            if nm.endswith("_fixed"):
                continue
            th, T, N, F = sweep(P, S[nm], ii); f = f1v(T, N, F)
            prec = 100 * T / np.maximum(1, T + F); rc = 100 * T / np.maximum(1, N)
            R["op_points"][gk][nm] = dict(max_f1=float(f.max()), r_at_fp=float(rc[F <= fpb].max(initial=0.0)),
                                          r_at_p=float(rc[prec >= pb].max(initial=0.0)),
                                          p_at_r=float(prec[rc >= f1s(*(x[ii] for x in base))[2]].max(initial=0.0)))
    R["calib"] = {nm: calib_metrics(S[nm], yDR) for nm in MM if not nm.endswith("_fixed")}
    print(f"main done {time.time() - t0:.0f}s", flush=True)
    # learning curve: same outer test folds, outer-train restricted to a random fraction of groups (clusters)
    R["learning_curve"] = {}
    for frac in (0.05, 0.1, 0.25, 0.5):
        for seed in range(3):
            u = np.random.default_rng(1000 + seed).random(int(cl.max()) + 1); sub = u[cl] < frac
            rr = {nm: run(MM[nm], sub=sub)[0] for nm in ("joint_lr", "factored", "factored_nolen", "joint_gbm")}
            rr["clpr_opt"] = run(MM["clpr_opt"], sub=sub)[0]
            R["learning_curve"][f"{frac:g}/{seed}"] = {
                nm: summarize(v, base, G, cl, a.boot, [(k, rr[k]) for k in ("joint_lr", "clpr_opt") if k != nm])
                for nm, v in rr.items()}
            print(f"lc {frac} {seed} " + " ".join(f"{nm}:{f1s(*v)[0]:.2f}" for nm, v in rr.items()) +
                  f" {time.time() - t0:.0f}s", flush=True)
    # factored vs joint for every recognizer (re-calibrated on that recognizer)
    R["transfer_pair"] = {}
    for rk in rks:
        rr = ({k: res[k] for k in ("det_fixed", "joint_lr", "factored", "factored_nolen", "factored_sel")} if rk == "struct"
              else {k: run(MM[k], rk)[0] for k in ("det_fixed", "joint_lr", "factored", "factored_nolen", "factored_sel")})
        R["transfer_pair"][rk] = {k: summarize(v, rr["det_fixed"], G, cl, a.boot, [("joint_lr", rr["joint_lr"])])
                                  for k, v in rr.items() if k != "det_fixed"}
        print(f"pair {rk} " + " ".join(f"{k}:{f1s(*v)[0]:.2f}" for k, v in rr.items()) + f" {time.time() - t0:.0f}s", flush=True)
    json.dump(R, open(out, "x", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"done {time.time() - t0:.0f}s -> {out}")


def cmd_cross(a):
    """Calibrator reuse across a component swap. Source A = (--cache, --rec-a), target B = (--cache-b, --rec-b); both
    caches hold the same dev images (same folds). For every outer fold: calibrators come from the outer-train images
    only; the outer-test images of B are scored. Variants:
      full      - everything re-fitted on B (inner CV threshold on B)
      norecal   - calibrator AND threshold from A, applied unchanged to B
      refitD    - factored only: P(R|D) kept from A, P(D) re-fitted on B (threshold by inner CV on B)
      refitR    - factored only: P(D) kept from A, P(R|D) re-fitted on B
    Detector swap -> refitD is the variant the factorisation makes possible; recognizer swap -> refitR."""
    global FINE
    FINE = True
    os.makedirs(a.out, exist_ok=True); out = os.path.join(a.out, "cross.json")
    if os.path.exists(out):
        sys.exit(f"{out} exists: refusing to overwrite")
    DA = pickle.load(open(os.path.join(a.cache, "cands_multi.pkl"), "rb"))
    DB = pickle.load(open(os.path.join(a.cache_b or a.cache, "cands_multi.pkl"), "rb"))
    rA, rB = DA["recs"], DB["recs"]; t0 = time.time()
    assert [(r["ds"], r["fn"]) for r in rA] == [(r["ds"], r["fn"]) for r in rB], "caches hold different images"
    of, inf, cl, _ = folds(rB)
    G = {"ALL": np.arange(len(rB))}
    for ds in ("ccpd", "ccpd_deg", "crpd"):
        G[ds] = np.array([i for i, r in enumerate(rB) if r["ds"] == ds])
    XA, yDA, yDRA, ownA, PA = table(rA, a.rec_a); XB, yDB, yDRB, ownB, PB = table(rB, a.rec_b)
    cA, cB = of[ownA], of[ownB]; iA, iB = inf[ownA], inf[ownB]
    fD = lambda X, yD, m: fit_lr(X[m], yD[m], DC)
    fR = lambda X, yD, yDR, m: fit_lr(X[m & (yD == 1)], yDR[m & (yD == 1)], RC)
    A_ = (XA, yDA, yDRA); B_ = (XB, yDB, yDRB)
    def fac(mA, mB, d_from, r_from):
        src = {"A": (A_, mA), "B": (B_, mB)}
        (Xd, yd, _), md = src[d_from]; (Xr, yr, yrr), mr = src[r_from]
        pd_, pr_ = fD(Xd, yd, md), fR(Xr, yr, yrr, mr); return lambda Z: pd_(Z) * pr_(Z)
    def jnt(mA, mB, frm):
        (X, _, yrr), m = {"A": (A_, mA), "B": (B_, mB)}[frm]; return fit_lr(X[m], yrr[m], list(range(len(FNAMES))))
    V = {"joint_full": (lambda mA, mB: jnt(mA, mB, "B"), "B"), "joint_norecal": (lambda mA, mB: jnt(mA, mB, "A"), "A"),
         "factored_full": (lambda mA, mB: fac(mA, mB, "B", "B"), "B"),
         "factored_norecal": (lambda mA, mB: fac(mA, mB, "A", "A"), "A"),
         "factored_refitD": (lambda mA, mB: fac(mA, mB, "B", "A"), "B"),
         "factored_refitR": (lambda mA, mB: fac(mA, mB, "A", "B"), "B")}
    res = {}
    for nm in ("det_fixed", "det_opt", "clpr_opt"):
        res[nm] = run_method(main_methods()[nm], XB, yDB, yDRB, PB, XB, PB, ownB, of, inf)[0]
    for nm, (bld, side) in V.items():
        T, N, F = (np.zeros(len(rB), int) for _ in range(3)); ch = []
        Xs, Ps, cs, ins = (XA, PA, cA, iA) if side == "A" else (XB, PB, cB, iB)
        for k in range(int(of.max()) + 1):
            te_i, tr_i = np.nonzero(of == k)[0], np.nonzero(of != k)[0]
            s_in = np.zeros(len(Xs))
            for j in range(int(inf.max()) + 1):
                app = (cs != k) & (ins == j)
                s_in[app] = bld((cA != k) & (iA != j), (cB != k) & (iB != j))(Xs[app])
            _, t = best_thr(Ps, s_in, tr_i)
            s = np.zeros(len(XB)); tec = cB == k; s[tec] = bld(cA != k, cB != k)(XB[tec])
            T[te_i], N[te_i], F[te_i] = counts(PB, s, t, te_i); ch.append(float(t))
        res[nm] = (T, N, F); print(f"{nm} {f1s(*res[nm])[0]:.2f} thr {np.round(ch, 3).tolist()} {time.time() - t0:.0f}s", flush=True)
    base = res["det_fixed"]
    R = dict(cache_a=DA.get("det"), rec_a=a.rec_a, cache_b=DB.get("det"), rec_b=a.rec_b, n_boot=a.boot,
             n_cand=dict(A=int(len(XA)), B=int(len(XB))), pos_rate_B=dict(D=float(yDB.mean()), DR=float(yDRB.mean())))
    R["results"] = {nm: summarize(v, base, G, cl, a.boot, [(k, res[k]) for k in ("det_opt", "clpr_opt", "joint_full", "factored_full")
                                                         if k != nm]) for nm, v in res.items()}
    json.dump(R, open(out, "x", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"done {time.time() - t0:.0f}s -> {out}")

STACK_W = []  # (w_det, w_rec, b) of every stacked fit, to read off how far the experts are from conditional independence


def poe(dc, rc, stack=False):
    """Probabilistic late fusion (CLOCs / ProbEn style). Two experts, each a logistic regression on its own inputs
    with the same target (D and R), fitted on all candidates. If the inputs are conditionally independent given the
    target, Bayes gives logit P(y|z1,z2) = logit P(y|z1) + logit P(y|z2) - logit P(y): no fusion parameters.
    stack=True learns the two fusion weights and a bias instead (weights near 1 = close to independence)."""
    from sklearn.linear_model import LogisticRegression
    def fit(X, yD, yDR):
        m1, m2 = lr().fit(X[:, dc], yDR), lr().fit(X[:, rc], yDR)
        L = lambda Z: np.c_[m1.decision_function(Z[:, dc]), m2.decision_function(Z[:, rc])]
        if stack:
            st = LogisticRegression(C=1e4, max_iter=1000).fit(L(X), yDR)
            STACK_W.append([float(st.coef_[0, 0]), float(st.coef_[0, 1]), float(st.intercept_[0])])
            return lambda Z: st.predict_proba(L(Z))[:, 1]
        q = float(np.clip(yDR.mean(), 1e-4, 1 - 1e-4)); lp = np.log(q / (1 - q))
        return lambda Z: 1 / (1 + np.exp(-(L(Z).sum(1) - lp)))
    return fit


def cmd_fusion(a):
    """Cross-domain mechanism check on the dev candidates (same nested CV / bootstrap as supp): is the gain of the
    calibrated score explained by probabilistic late fusion of a detector expert and a recognizer expert?
    poe2 / stack2: experts see only det conf / seq log-prob (the two signals of wsum_opt).
    poe / stack: detector+geometry expert vs recognizer expert, disjoint inputs (the joint_lr features)."""
    global FINE
    FINE = True
    os.makedirs(a.out, exist_ok=True); out = os.path.join(a.out, "fusion.json")
    if os.path.exists(out):
        sys.exit(f"{out} exists: refusing to overwrite")
    D = pickle.load(open(os.path.join(a.cache, "cands_multi.pkl"), "rb")); recs = D["recs"]; t0 = time.time()
    of, inf, cl, _ = folds(recs)
    G = {"ALL": np.arange(len(recs))}
    for ds in ("ccpd_deg", "crpd"):
        G[ds] = np.array([i for i, r in enumerate(recs) if r["ds"] == ds])
    DET, REC = [0, 1, 5, 6, 7], [2, 3, 4, 8]
    MM = main_methods()
    MM = {k: MM[k] for k in ("det_fixed", "wsum_opt", "joint_lr", "factored")}
    MM.update(poe2=Method("fit", poe([0], [2])), stack2=Method("fit", poe([0], [2], True)),
              poe=Method("fit", poe(DET, REC)), stack=Method("fit", poe(DET, REC, True)))
    R = dict(cache=D.get("det"), n_boot=a.boot, recs={})
    for rk in a.recs.split(",") if a.recs else ["struct", "ctc"]:
        X, yD, yDR, own, P = table(recs, rk); res, S = {}, {}
        for nm, M in MM.items():
            STACK_W.clear()
            res[nm], S[nm], _ = run_method(M, X, yD, yDR, P, X, P, own, of, inf)
            if nm.startswith("stack"):
                R.setdefault("stack_weights", {})[f"{rk}/{nm}"] = np.mean(STACK_W, 0).round(3).tolist()
            print(f"{rk} {nm} {f1s(*res[nm])[0]:.2f} {time.time() - t0:.0f}s", flush=True)
        base = res["det_fixed"]
        R["recs"][rk] = {nm: dict(summary=summarize(v, base, G, cl, a.boot,
                                                    [(k, res[k]) for k in ("wsum_opt", "joint_lr") if k != nm]),
                                  calib=calib_metrics(S[nm], yDR) if nm != "det_fixed" else None)
                         for nm, v in res.items()}
    json.dump(R, open(out, "x", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"done {time.time() - t0:.0f}s -> {out}")


def cmd_final(a):
    """One-time confirmation of the frozen method on test caches (exposed CCPD/CRPD test subsets + CLPD).
    Everything is fitted on the WHOLE dev cache: calibrators on all dev candidates, thresholds (and the wsum alpha)
    by the inner 3-fold CV on dev for fitted scorers, directly on dev for score rules. Test labels are used only for
    counting. Frozen choice (docs/ru_cal_plan.md 8.12): 'stack'. The other rows are the pre-declared comparators."""
    global FINE
    FINE = True
    os.makedirs(a.out, exist_ok=True); out = os.path.join(a.out, "final.json")
    if os.path.exists(out):
        sys.exit(f"{out} exists: refusing to overwrite")
    Dd = pickle.load(open(os.path.join(a.cache, "cands_multi.pkl"), "rb"))["recs"]
    Dt = pickle.load(open(os.path.join(a.cache_b, "cands_multi.pkl"), "rb"))["recs"]
    _, inf, _, _ = folds(Dd)
    DET, REC = [0, 1, 5, 6, 7], [2, 3, 4, 8]
    MM = main_methods()
    MM = {k: MM[k] for k in ("det_fixed", "det_opt", "clpr_opt", "wsum_opt", "joint_lr", "factored")}
    MM["stack"] = Method("fit", poe(DET, REC, True))
    G = {ds: np.array([i for i, r in enumerate(Dt) if r["ds"] == ds]) for ds in sorted({r["ds"] for r in Dt})}
    G["ALL"] = np.arange(len(Dt)); cl = np.arange(len(Dt))  # bootstrap unit: test image
    if a.cluster == "plate":  # same car recaptured (holdout: 2,205 plate groups) -> one cluster per plate string
        key = ["|".join(sorted(g["text"] for g in r["gts"])) or f"img{i}" for i, r in enumerate(Dt)]
        uk = {k: j for j, k in enumerate(sorted(set(key)))}; cl = np.array([uk[k] for k in key])
    R = dict(dev_images=len(Dd), test_images={k: int(len(v)) for k, v in G.items()}, n_boot=a.boot, frozen="stack", recs={}, cluster=a.cluster, n_clusters=int(cl.max() + 1))
    for rk in a.recs.split(",") if a.recs else ["struct", "ctc"]:
        X, yD, yDR, own, P = table(Dd, rk); Xt, _, yDRt, _, Pt = table(Dt, rk); alli = np.arange(len(Dd))
        res, info = {}, {}
        for nm, M in MM.items():
            if M.kind == "fixed":
                fn, t, prm = M.fn, M.thr, None
            elif M.kind == "score":
                f, t, prm = max((best_thr(P, M.fn(X, p), alli) + (p,) for p in M.params), key=lambda x: (x[0], x[1]))
                fn = lambda Z, prm=prm, M=M: M.fn(Z, prm)
            else:
                s_in = np.zeros(len(X)); ci = inf[own]
                for j in range(int(inf.max()) + 1):
                    s_in[ci == j] = M.fn(X[ci != j], yD[ci != j], yDR[ci != j])(X[ci == j])
                _, t = best_thr(P, s_in, alli); fn = M.fn(X, yD, yDR); prm = None
            s = fn(Xt); res[nm] = counts(Pt, s, t, np.arange(len(Dt)))
            info[nm] = dict(thr=float(t), param=prm, calib=calib_metrics(s, yDRt) if M.kind == "fit" else None)
            print(f"{rk} {nm} thr {t:.4f} " + " ".join(f"{g}:{f1s(*(x[ii] for x in res[nm]))[0]:.2f}" for g, ii in G.items()), flush=True)
        base = res["det_fixed"]
        R["recs"][rk] = {nm: dict(summary=summarize(v, base, G, cl, a.boot,
                                                    [(k, res[k]) for k in ("wsum_opt", "joint_lr", "clpr_opt") if k != nm]), **info[nm])
                         for nm, v in res.items()}
    json.dump(R, open(out, "x", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"-> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "report", "supp", "cross", "fusion", "final"])
    ap.add_argument("--cache-b", default="", help="cross: target cache dir (default --cache)")
    ap.add_argument("--rec-a", default="struct"); ap.add_argument("--rec-b", default="struct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="", help="supp: directory holding cands_multi.pkl (default --out)")
    ap.add_argument("--det", default="runs/det/det_main/weights/best.pt")
    ap.add_argument("--ccpd-frac", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--recs", default="", help="comma list of RECS keys for cache (default: all available)")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "holdout"],
                    help="cache: dev (clean dev), test (TEST_SETS) or holdout (sealed CCPD holdout, once)")
    ap.add_argument("--holdout-tsv", default=HOLDOUT_TSV)
    ap.add_argument("--cluster", default="image", choices=["image", "plate"], help="final: bootstrap cluster")
    ap.add_argument("--sets", default="", help="cache --split test: comma list of TEST_SETS tags (default all)")
    a = ap.parse_args()
    {"cache": cmd_cache, "report": cmd_report, "supp": cmd_supp, "cross": cmd_cross, "fusion": cmd_fusion, "final": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    main()
