# RU-Cal

Research code for *Whole-Plate Correctness Calibration for Candidate Rescoring in Two-Stage License Plate Recognition*. RU-Cal fuses logistic-regression scores from detection and recognition features to estimate the probability of correct localization and exact whole-plate transcription.

**Paper authors:** Ying Chen, Shiyi Tan, Zexin Zheng, Jialing Huang, Sheng Huang.

## Recompute the LSV-LP results

Run from the repository root with Python 3.12.

```sh
python -m pip install numpy==2.5.4
python scripts/replay_lsvlp.py
```

This reconstructs precision, recall, F1 and the paired 95% bootstrap intervals for all seven methods and both recognizers, using anonymous TP, GT and FP totals for 420 video clusters. The script validates every result against the reference in `results/lsvlp_reference.json`. Bootstrap draws use seed 0 and 10,000 resamples. Reported F1 changes are computed before rounding.

| Recognizer | Detection-threshold baseline F1 | RU-Cal F1 | Paired change in F1 (pp) [95% CI] |
| --- | ---: | ---: | ---: |
| StructLPR | 63.36 | 67.18 | +3.83 [3.17, 4.57] |
| CTC | 61.10 | 64.90 | +3.80 [3.23, 4.44] |

The replay evaluates the score aggregation and uncertainty calculation from released cluster counts. Image-level inference runs through the separate workflow below.

## Run image-level evaluation

Install the dependencies in `requirements.txt`. The evaluation was verified with NumPy 2.5.4, scikit-learn 1.9.1 and PyTorch 2.11.0 with CUDA 12.8. Where needed, select the appropriate [PyTorch wheel](https://pytorch.org/get-started/locally/) for your hardware.

Download the official [LSV-LP](https://github.com/Forest-art/LSV-LP) test release. The input directory must contain `videos/` and `jsons/`, with paired `move2move.zip`, `move2static.zip` and `static2move.zip` in both directories. The preparation script uses the published normalized `licPoly` coordinates directly when writing detector labels. It preserves geometry-only labels and applies the fixed zero-area frame exclusion rule.

```sh
python -m pip install -r requirements.txt
python scripts/lsvlp_prep.py --source /path/to/lsvlp/test --out work/lsvlp-prep
python scripts/lsvlp_cache.py --prep work/lsvlp-prep --det /path/to/detector.pt --struct /path/to/struct.pt --ctc /path/to/ctc.pt --out work/lsvlp-cache
python scripts/lsvlp_eval.py --prep work/lsvlp-prep --cache work/lsvlp-cache/cands_multi.pkl --out work/lsvlp-results.json
```

Image-level inference with the original candidate pool requires the three paper checkpoints. Their SHA-256 fingerprints are in `configs/lsvlp_frozen_choices.json`. This repository provides source code, training recipes and the frozen calibrator parameters. The detector and recognizer checkpoints, raw datasets and per-frame prediction caches are separate inputs. Load only trusted local checkpoint and cache files.

The evaluation uses logits and thresholds exported from the original development fits. Authors with the original development cache can pass `--development-cache /path/to/dev/cands_multi.pkl` to refit the seven rules, verify the thresholds and rescore. Leave this option unset to use the exported models. The optional `--video-counts` path writes cluster totals in the same format as the replay example.

### Development and training

- `scripts/ru_cal.py` implements feature extraction, whole-plate matching, grouped nested cross-validation, threshold selection and the candidate-scoring comparisons.
- `configs/ru_cal_struct.json` and `configs/ru_cal_ctc.json` contain the two normalized feature experts, fusion coefficients and frozen operating points. The feature order and detector and recognizer identifiers are recorded in each file.
- `scripts/export_rucal.py` and `scripts/export_lsvlp_baselines.py` convert the fitted scikit-learn models to numeric JSON parameters.
- `lpr/` contains the recognition models and shared inference code. Preparation and training CLI entry points are in `scripts/prepare_*.py`, `scripts/train_det.py` and `scripts/train_rec.py`. The recorded training options are in `configs/training_recipe.json`.

The recognizer training sources are [CCPD](https://github.com/detectRecog/CCPD), [CRPD](https://github.com/yxgong0/CRPD) and [CBLPRD-330k](https://github.com/SunlifeV/CBLPRD-330k). [CLPD](https://github.com/wangpengnorman/CLPD_dataset) is an external benchmark. Obtain each dataset from its original release under its applicable terms. Retraining on those datasets does not guarantee byte-identical checkpoints.
