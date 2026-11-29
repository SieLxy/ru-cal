"""Single source of truth for where outputs live.

outputs/
  det/<family>/<run>/        detectors   (family: yolo11n-pose, rfdetr-small, ...)
  rec/<family>/<run>/        recognizers (family: structlpr, structlpr-nomask, ctc)
  eval/e2e/<tag>.json        end-to-end evaluations       (tags starting with ccpd_ / crpd_)
  eval/det/<tag>.json        detector analyses            (all other tags)
  eval/conf_select/          thresholds selected on val
  reports/                   results.md, results.json, figures/
  logs/{pipeline,jobs,data_prep}/
  status/                    stage markers (ALL_DONE, ...)
  archive/                   smoke tests, backups, old tracking files
  INDEX.md, index.json       one row per run (built by tools/index.py)

Every run directory holds run.json (task, family, args, status, timestamps, key metric).
Readers also look in the old layout (runs/...) so that results written before the move stay usable.
"""
import glob, json, os, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "outputs")
LEGACY = os.path.join(ROOT, "runs")
REPORTS = os.path.join(OUT, "reports")
LOGS = os.path.join(OUT, "logs")
STATUS = os.path.join(OUT, "status")
ARCHIVE = os.path.join(OUT, "archive")
CONF_SELECT = os.path.join(OUT, "eval", "conf_select")

REC_FAMILY = {"struct": "structlpr", "struct_nomask": "structlpr-nomask", "struct_norel": "structlpr-norel",
              "struct_nolen": "structlpr-nolen", "struct_nols": "structlpr-nols", "struct_plainls": "structlpr-plainls",
              "struct_deep": "structlpr-deep", "ctc": "ctc", "lprnet": "lprnet", "crnn": "crnn"}
RFDETR_FAMILY = {s: f"rfdetr-{s}" for s in ("nano", "small", "medium", "base", "large")}


def yolo_family(model):
    """'yolo11n-pose.pt' -> 'yolo11n-pose'; a fine-tune from an existing run keeps that run's family."""
    stem = os.path.splitext(os.path.basename(model))[0]
    if stem not in ("best", "last"):
        return stem
    parts = os.path.normpath(os.path.abspath(model)).split(os.sep)  # ... det/<family>/<run>/weights/best.pt
    if len(parts) >= 5 and parts[-5] == "det":
        return parts[-4]
    return "yolo11n-pose"  # legacy runs/det/<run>/weights/best.pt: every legacy YOLO run is yolo11n-pose


def _first(paths):
    return next((p for p in paths if os.path.exists(p)), None)


# ---------------------------------------------------------------- run directories
def new_run_dir(task, family, name):
    d = os.path.join(OUT, task, family, name)
    os.makedirs(d, exist_ok=True)
    return d


def find_run(task, name):
    """-> run directory (new layout first, then legacy runs/det, runs/rfdetr, runs/rec) or None."""
    hits = glob.glob(os.path.join(OUT, task, "*", name))
    if hits:
        return hits[0]
    legacy = [os.path.join(LEGACY, task, name)] + ([os.path.join(LEGACY, "rfdetr", name)] if task == "det" else [])
    return _first(legacy)


def rec_file(name, fn):
    d = find_run("rec", name)
    return os.path.join(d, fn) if d else os.path.join(OUT, "rec", "_missing", name, fn)


def det_weights(name):
    """best weights of a detector run: YOLO weights/best.pt or RF-DETR checkpoint_best_total.pth."""
    d = find_run("det", name)
    return _first([os.path.join(d, "weights", "best.pt"), os.path.join(d, "checkpoint_best_total.pth")]) if d else None


def list_runs(task):
    """-> {name: dir} over new and legacy layouts (new wins)."""
    out = {}
    legacy = [os.path.join(LEGACY, task)] + ([os.path.join(LEGACY, "rfdetr")] if task == "det" else [])
    for base in legacy:
        for d in glob.glob(os.path.join(base, "*")):
            if os.path.isdir(d):
                out[os.path.basename(d)] = d
    for d in glob.glob(os.path.join(OUT, task, "*", "*")):
        if os.path.isdir(d):
            out[os.path.basename(d)] = d
    return out


# ---------------------------------------------------------------- evaluations
def eval_kind(tag):
    return "e2e" if tag.startswith(("ccpd_", "crpd_", "clean_ccpd_", "clean_crpd_")) else "det"


def eval_out(tag):
    p = os.path.join(OUT, "eval", eval_kind(tag), tag + ".json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def _eval_candidates(tag):
    """Preferred location first; preserve reads of clean_* results formerly filed under det/."""
    kind = eval_kind(tag)
    candidates = [os.path.join(OUT, "eval", kind, tag + ".json")]
    if kind == "e2e":
        candidates.append(os.path.join(OUT, "eval", "det", tag + ".json"))
    candidates.append(os.path.join(LEGACY, "eval", tag + ".json"))
    return candidates


def eval_path(tag):
    return _first(_eval_candidates(tag))


def list_evals(kind):
    """List actual evaluation schemas, not derived aggregates. No file is moved or rewritten."""
    if kind not in ("e2e", "det"):
        raise ValueError(f"Unknown evaluation kind: {kind}")
    tags = set()
    for base in (os.path.join(LEGACY, "eval"), os.path.join(OUT, "eval", "det"),
                 os.path.join(OUT, "eval", "e2e")):
        tags.update(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(base, "*.json")))
    out = {}
    for tag in sorted(tags):
        if eval_kind(tag) != kind:
            continue
        p = eval_path(tag)
        if not p:
            continue
        # same30k_ccpd.json / same_crpd.json are derived comparisons, not eval_det/eval_e2e output.
        with open(p, encoding="utf-8") as f:
            result = json.load(f)
        if kind == "e2e":
            valid = isinstance(result.get("results"), dict) and "ALL" in result["results"] and "timing" in result
        else:
            valid = isinstance(result.get("ALL"), dict) and "recall60" in result["ALL"]
        if valid:
            out[tag] = p
    return out

def model_id(path):
    """Layout-independent identity of a weights file: '<run>/<file>' (e.g. 'det_main/best.pt').
    Used for cache keys so that moving runs between runs/ and outputs/ does not change them."""
    p = os.path.normpath(os.path.abspath(path))
    parent = os.path.dirname(p)
    run = os.path.dirname(parent) if os.path.basename(parent) == "weights" else parent
    return f"{os.path.basename(run)}/{os.path.basename(p)}"


def conf_select_key(det, rec, imgsz, rectify, prep):
    import hashlib
    s = f"{model_id(det)}|{model_id(rec)}|{imgsz}|{rectify}|{os.path.normpath(prep).replace(os.sep, '/')}"
    return hashlib.md5(s.encode()).hexdigest()[:12]


def conf_select_path(key):
    """read: new or legacy; write: new."""
    return _first([os.path.join(CONF_SELECT, key + ".json"), os.path.join(LEGACY, "eval", "conf_select", key + ".json")]) \
        or os.path.join(CONF_SELECT, key + ".json")


# ---------------------------------------------------------------- stage markers
def marker(name):
    """read: outputs/status/<name> or legacy runs/<name> (or runs/det/<name>)."""
    return _first([os.path.join(STATUS, name), os.path.join(LEGACY, name), os.path.join(LEGACY, "det", name)]) \
        or os.path.join(STATUS, name)


def done(name):
    return os.path.exists(marker(name))


def mark(name):
    os.makedirs(STATUS, exist_ok=True)
    open(os.path.join(STATUS, name), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


# ---------------------------------------------------------------- run manifest
def write_manifest(run_dir, **kw):
    """Merge kw into <run_dir>/run.json (task, family, name, args, status, started, finished, metric...)."""
    p = os.path.join(run_dir, "run.json")
    m = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
    m.update(kw)
    json.dump(m, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return m


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")
