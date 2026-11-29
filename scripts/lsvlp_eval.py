"""Score the frozen seven-method comparison with paired video-cluster intervals."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ru_cal as rc
from export_rucal import score as stack_score
from lsvlp_cache import FROZEN_CHOICES, RECOGNIZERS


METHODS = ("det_fixed", "det_opt", "clpr_opt", "wsum_opt", "joint_lr", "factored", "stack")
COMPARATORS = ("joint_lr", "wsum_opt", "clpr_opt")


def frozen_scorers(dev, recognizer, reference):
    """Recreate the dev-only choices in ru_cal.cmd_final and check their recorded values."""
    rc.FINE = True
    X, yD, yDR, own, per_image = rc.table(dev, recognizer)
    _, inner, _, _ = rc.folds(dev)
    folds = inner[own]
    indices = np.arange(len(dev))
    methods = rc.main_methods()
    methods["stack"] = rc.Method("fit", rc.poe([0, 1, 5, 6, 7], [2, 3, 4, 8], True))
    scorers = {}
    for name in METHODS:
        method = methods[name]
        param = None
        if method.kind == "fixed":
            scorer, threshold = method.fn, method.thr
        elif method.kind == "score":
            _, threshold, param = max((rc.best_thr(per_image, method.fn(X, p), indices) + (p,)
                                       for p in method.params), key=lambda x: (x[0], x[1]))
            scorer = lambda features, fn=method.fn, p=param: fn(features, p)
        else:
            out_of_fold = np.zeros(len(X))
            for fold in np.unique(folds):
                test = folds == fold
                fit = method.fn(X[~test], yD[~test], yDR[~test])
                out_of_fold[test] = fit(X[test])
            _, threshold = rc.best_thr(per_image, out_of_fold, indices)
            scorer = method.fn(X, yD, yDR)
        saved = reference[recognizer][name]
        if not np.isclose(threshold, saved["thr"], atol=1e-8, rtol=0) or param != saved["param"]:
            raise ValueError(f"Frozen dev choice differs for {recognizer}/{name}")
        scorers[name] = (scorer, float(saved["thr"]), saved["param"])
    return scorers


def exported_scores(recognizer, choices):
    """Use the same fitted models as plain numeric parameters, without loading dev data."""
    config_dir = FROZEN_CHOICES.parent
    models = json.loads((config_dir / "lsvlp_linear_baselines.json").read_text(encoding="utf-8"))[recognizer]
    stack = json.loads((config_dir / f"ru_cal_{recognizer}.json").read_text(encoding="utf-8"))

    def linear(model, x):
        z = (x - model["mean"]) / model["scale"]
        return expit(z @ np.array(model["coef"]) + model["intercept"])

    scorers = {
        "det_fixed": rc.conf_s,
        "det_opt": rc.conf_s,
        "clpr_opt": rc.clpr_s,
        "wsum_opt": lambda x: rc.wsum_s(x, choices["wsum_opt"]["param"]),
        "joint_lr": lambda x: linear(models["joint"], x),
        "factored": lambda x: (linear(models["localization"], x[:, rc.DC])
                               * linear(models["readability"], x[:, rc.RC])),
        "stack": lambda x: stack_score(stack, x),
    }
    return {name: (scorers[name], choices[name]["thr"], choices[name]["param"]) for name in METHODS}


def frame_clusters(prep, test, manifest):
    with (prep / "frames.tsv").open(encoding="utf-8") as stream:
        rows = [line.rstrip("\n").split("\t") for line in stream]
    video_of = {row[0]: row[2] for row in rows}
    if (len(video_of) != len(rows) or len(test) != len(video_of) or
            {row["fn"] for row in test} != video_of.keys()):
        raise ValueError("Candidate cache and the frozen test frame manifest differ")
    _, clusters = np.unique([video_of[row["fn"]] for row in test], return_inverse=True)
    if len(set(clusters)) != manifest["total"]["videos"]:
        raise ValueError("Unexpected number of video clusters")
    return clusters


def plate_groups(text):
    if not text:
        return ()
    groups = []
    if len(text) == 8:
        groups.append("eight_character")
    if text.endswith(("港", "澳")):
        groups.append("hong_kong_macao_suffix")
    return groups


def matched_plates(per_image, scores, threshold):
    """Use the same IoU-ordered one-to-one matches as counts()."""
    for image, row in enumerate(per_image):
        keep = np.nonzero(scores[row["idx"]] >= threshold)[0]
        matches = rc.greedy_match([(overlap, gt, int(local)) for local in keep
                                   for overlap, gt in row["tp"][local]])
        for gt, _ in matches:
            yield image, gt


def oracle_and_groups(test, per_image, scores, thresholds, baseline, n_candidates):
    groups_by_plate = {(i, j): plate_groups(gt["text"]) for i, row in enumerate(test)
                       for j, gt in enumerate(row["gts"]) if gt["text"]}
    n_by_group = Counter(group for labels in groups_by_plate.values() for group in labels)
    num_truth = sum(row["n"] for row in per_image)
    matched = Counter()
    oracle = np.ones(n_candidates)
    oracle_tp = 0
    for pair in matched_plates(per_image, oracle, 0):
        oracle_tp += 1
        matched.update(("oracle", group) for group in groups_by_plate[pair])
    typed = {}
    for method in ("det_fixed", "stack"):
        for pair in matched_plates(per_image, scores[method], thresholds[method]):
            matched.update((method, group) for group in groups_by_plate[pair])
    for group in ("eight_character", "hong_kong_macao_suffix"):
        count = n_by_group[group]
        typed[group] = {"n": count, "correct": {m: matched[m, group] for m in ("det_fixed", "stack", "oracle")}}
        typed[group]["recall_pct"] = {m: 100 * val / count if count else None
                                      for m, val in typed[group]["correct"].items()}
    typed["double_row"] = {"available": False, "reason": "No row-layout field in the release annotations"}
    base_tp = int(baseline[0].sum())
    return (dict(gt_transcribed=num_truth, oracle_tp=oracle_tp, baseline_tp=base_tp,
                 oracle_recall=100 * oracle_tp / num_truth, baseline_recall=100 * base_tp / num_truth,
                 recoverable_recall_pp=100 * (oracle_tp - base_tp) / num_truth,
                 recoverable_plates=oracle_tp - base_tp), typed)


def verdict(interval):
    return "confirmed" if interval[0] > 0 else "reversed" if interval[1] < 0 else "unconfirmed"


def video_count_rows(recognizer, method, counts, clusters, n_clusters):
    pooled = [np.bincount(clusters, weights=v, minlength=n_clusters).astype(int) for v in counts]
    return [(recognizer, method, index, int(tp), int(gt), int(fp))
            for index, (tp, gt, fp) in enumerate(zip(*pooled))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prep", type=Path, required=True)
    parser.add_argument("--development-cache", type=Path,
                        help="Refit from the trusted original development cache instead of using exported models")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--video-counts", type=Path, help="Also write anonymous video-cluster counts as CSV")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.video_counts is not None and (args.video_counts == args.out or args.video_counts.exists()):
        raise FileExistsError(args.video_counts)
    manifest = json.loads((args.prep / "manifest.json").read_text(encoding="utf-8"))
    frozen = json.loads(FROZEN_CHOICES.read_text(encoding="utf-8"))
    if args.development_cache is None:
        by_rec = {name: exported_scores(name, frozen["recs"][name]) for name in RECOGNIZERS}
    else:
        with args.development_cache.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest != frozen["development_cache_sha256"]:
                raise ValueError("Development cache differs from the frozen paper cache")
            f.seek(0)
            dev = pickle.load(f)["recs"]
        by_rec = {name: frozen_scorers(dev, name, frozen["recs"]) for name in RECOGNIZERS}
    with args.cache.open("rb") as f:
        cache = pickle.load(f)
    if set(cache["recs_paths"]) != set(RECOGNIZERS):
        raise ValueError("Candidate cache must contain both paper recognizers")
    test = cache["recs"]
    clusters = frame_clusters(args.prep, test, manifest)
    indices = np.arange(len(test))
    n_clusters = int(clusters.max()) + 1
    output = dict(data=manifest["total"], cluster="video",
                  n_clusters=n_clusters, n_boot=10000, recs={})
    video_counts = []
    for name, scorers in by_rec.items():
        X, _, _, _, per_image = rc.table(test, name)
        scores, thresholds, res = {}, {}, {}
        for method, (scorer, threshold, param) in scorers.items():
            scores[method] = scorer(X)
            thresholds[method] = threshold
            res[method] = rc.counts(per_image, scores[method], threshold, indices)
            if args.video_counts is not None:
                video_counts.extend(video_count_rows(name, method, res[method], clusters, n_clusters))
        baseline = res["det_fixed"]
        results = {}
        for method in METHODS:
            extra = [(k, res[k]) for k in COMPARATORS] if method == "stack" else ()
            result = rc.summarize(res[method], baseline, {"ALL": indices}, clusters, 10000, extra)["ALL"]
            result.update(threshold=thresholds[method], param=scorers[method][2],
                          tp=int(res[method][0].sum()), gt=int(res[method][1].sum()),
                          fp=int(res[method][2].sum()))
            results[method] = result
        oracle, plate_types = oracle_and_groups(test, per_image, scores, thresholds, baseline, len(X))
        if oracle["gt_transcribed"] != manifest["total"]["transcribed"]:
            raise ValueError("Scoring denominator differs from the conversion manifest")
        output["recs"][name] = dict(candidates=len(X), methods=results, oracle=oracle,
                                    plate_types=plate_types, verdict=verdict(results["stack"]["ci"]))
        print(f"{name}: counted all seven frozen methods over {len(test)} frames", flush=True)
    with args.out.open("x", encoding="utf-8") as dest:
        json.dump(output, dest, indent=2, ensure_ascii=False)
    if args.video_counts is not None:
        with args.video_counts.open("x", encoding="utf-8", newline="") as dest:
            writer = csv.writer(dest, lineterminator="\n")
            writer.writerow(("recognizer", "method", "cluster", "tp", "gt", "fp"))
            writer.writerows(video_counts)


if __name__ == "__main__":
    main()
