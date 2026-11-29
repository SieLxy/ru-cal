"""Recompute the LSV-LP paper metrics from anonymous video-cluster counts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("det_fixed", "det_opt", "clpr_opt", "wsum_opt", "joint_lr", "factored", "stack")
RECOGNIZERS = ("struct", "ctc")


def read_counts(path, n_clusters):
    counts = {rec: {method: np.full((n_clusters, 3), -1, dtype=int)
                    for method in METHODS} for rec in RECOGNIZERS}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            cluster = int(row["cluster"])
            tp, gt, fp = (int(row[k]) for k in ("tp", "gt", "fp"))
            table = counts[row["recognizer"]][row["method"]]
            if not 0 <= cluster < n_clusters or min(tp, gt, fp) < 0 or tp > gt:
                raise ValueError(f"Invalid video-count row for cluster {cluster}")
            if table[cluster, 0] != -1:
                raise ValueError(f"Duplicate video-count row for cluster {cluster}")
            table[cluster] = tp, gt, fp
    for methods in counts.values():
        baseline = methods["det_fixed"][:, 1]
        if any(np.any(v < 0) or not np.array_equal(v[:, 1], baseline) for v in methods.values()):
            raise ValueError("Missing counts or different ground truths across methods")
    return counts


def f1(tp, gt, fp):
    return 100 * 2 * tp / np.maximum(1, gt + tp + fp)


def summarize(counts, n_clusters, n_boot):
    rng = np.random.default_rng(0)
    probabilities = np.full(n_clusters, 1.0 / n_clusters)
    # The same paired bootstrap sample is applied to every method and recognizer.
    weights = np.concatenate([
        rng.multinomial(n_clusters, probabilities, size=min(250, n_boot - start))
        for start in range(0, n_boot, 250)
    ]).astype(float)
    report = {}
    for recognizer, methods in counts.items():
        base = methods["det_fixed"]
        base_f1 = f1(*base.sum(axis=0))
        base_boot = f1(*(weights @ base).T)
        report[recognizer] = {}
        for method, rows in methods.items():
            tp, gt, fp = (int(v) for v in rows.sum(axis=0))
            point = float(f1(tp, gt, fp))
            differences = f1(*(weights @ rows).T) - base_boot
            report[recognizer][method] = dict(
                p=100 * tp / max(1, tp + fp), r=100 * tp / max(1, gt),
                f1=point, diff=point - base_f1,
                ci=np.percentile(differences, [2.5, 97.5]).tolist(), tp=tp, gt=gt, fp=fp,
            )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=Path, default=ROOT / "results/lsvlp_video_counts.csv")
    parser.add_argument("--reference", type=Path, default=ROOT / "results/lsvlp_reference.json")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    n_clusters, n_boot = reference["n_clusters"], reference["n_boot"]
    counts = read_counts(args.counts, n_clusters)
    report = summarize(counts, n_clusters, n_boot)
    for recognizer in RECOGNIZERS:
        print(f"\n{recognizer}:")
        print(f"{'Method':<15} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Delta F1 [95% CI]':>25}")
        for method in METHODS:
            row = report[recognizer][method]
            expected = reference["recs"][recognizer][method]
            for metric, value in row.items():
                np.testing.assert_allclose(value, expected[metric], rtol=0, atol=1e-8,
                                           err_msg=f"{recognizer}/{method}/{metric}")
            lo, hi = row["ci"]
            diff = f"{row['diff']:+.2f} [{lo:+.2f}, {hi:+.2f}]"
            print(f"{method:<15} {row['p']:>9.2f}% {row['r']:>7.2f}% "
                  f"{row['f1']:>7.2f}% {diff:>25}")
    print(f"\nMatches the reference across {n_clusters} videos and {n_boot:,} resamples.")


if __name__ == "__main__":
    main()
