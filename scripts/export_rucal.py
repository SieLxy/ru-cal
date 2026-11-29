"""Export the frozen RU-Cal scorer (stack fusion, docs/ru_cal_plan.md 8.12-8.13) for deployment in lpr/service.py.
Refits exactly what cmd_final fitted: both experts and the stacker on ALL dev candidates of the det_main cache with the
struct recognizer; the threshold is the one cmd_final chose by inner 3-fold CV on dev (read from final.json, not re-chosen).
Writes plain JSON (scaler mean/scale, coefficients) so the service needs no sklearn, and checks that the JSON scorer
reproduces sklearn's scores on every dev candidate. Dev only; no test or holdout data is read.
  python scripts/export_rucal.py --cache outputs/analysis/ru_cal_20261124 --final outputs/analysis/ru_cal_final_20261126/final.json \
      --out outputs/rucal/rucal_struct_detmain.json
"""
import argparse, json, os, pickle, sys
import numpy as np
sys.path[:0] = [os.path.join(os.path.dirname(__file__), ".."), os.path.dirname(__file__)]
from ru_cal import table, lr, FNAMES
from sklearn.linear_model import LogisticRegression

DET, REC = [0, 1, 5, 6, 7], [2, 3, 4, 8]


def lin(pipe):
    sc, m = pipe.steps[0][1], pipe.steps[1][1]
    return dict(mean=sc.mean_.tolist(), scale=sc.scale_.tolist(), coef=m.coef_[0].tolist(), intercept=float(m.intercept_[0]))


def score(js, X):
    def lg(e, Z):
        return ((Z - np.array(e["mean"])) / np.array(e["scale"])) @ np.array(e["coef"]) + e["intercept"]
    L = np.c_[lg(js["det_expert"], X[:, js["det_features"]]), lg(js["rec_expert"], X[:, js["rec_features"]])]
    return 1 / (1 + np.exp(-(L @ np.array(js["stack"]["coef"]) + js["stack"]["intercept"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--final", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--rec", default="struct")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists")
    D = pickle.load(open(os.path.join(a.cache, "cands_multi.pkl"), "rb"))
    X, yD, yDR, own, P = table(D["recs"], a.rec)
    m1, m2 = lr().fit(X[:, DET], yDR), lr().fit(X[:, REC], yDR)
    L = np.c_[m1.decision_function(X[:, DET]), m2.decision_function(X[:, REC])]
    st = LogisticRegression(C=1e4, max_iter=1000).fit(L, yDR)
    thr = json.load(open(a.final, encoding="utf-8"))["recs"][a.rec]["stack"]["thr"]
    js = dict(method="RU-Cal (stack late fusion), frozen 2026-11-26", features=FNAMES, det_features=DET, rec_features=REC,
              det_expert=lin(m1), rec_expert=lin(m2), stack=dict(coef=st.coef_[0].tolist(), intercept=float(st.intercept_[0])),
              threshold=float(thr), detector=D.get("det"), recognizer=D["recs_paths"][a.rec], candidate_conf=0.01,
              candidate_nms_iou=0.7, max_det=50, imgsz=640, n_dev_candidates=int(len(X)),
              note="features: conf, log conf, seq log-prob (+ length head), min char prob, length-head prob, mean keypoint conf, "
                   "log box height, box aspect, mainland format flag; valid only for this detector + recognizer pair")
    s_sk = st.predict_proba(L)[:, 1]; s_js = score(js, X)
    js["check_max_abs_diff_vs_sklearn"] = float(np.abs(s_sk - s_js).max())
    print(f"dev candidates {len(X)}  threshold {thr:.4f}  stack w {np.round(st.coef_[0], 3).tolist()} b {st.intercept_[0]:.3f}"
          f"  max |json - sklearn| {js['check_max_abs_diff_vs_sklearn']:.2e}  kept on dev {np.mean(s_js >= thr):.3f}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(js, open(a.out, "x", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
