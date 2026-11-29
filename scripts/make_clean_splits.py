"""Build the frozen clean-protocol splits (see docs/clean_protocol.md). Read-only on data/; writes data/clean/.

CRPD
  train_core : official train images, minus dev scenes, minus images whose plate string occurs in official test,
               minus images in a non-weak cross-split near-duplicate pair with test (neardup_crpd.json)
  dev        : whole camera scenes held out from official train (DEV_SCENES), same exclusions,
               plus: dev images sharing a plate string with train_core are dropped
  official val is NOT used (shares 6/7 test cameras and 1,106 plate-matched images with test)
  test       : official test, already exposed to model selection -> "exposed_test" (reported, never selects)

CCPD
  train_core : prepared Fair train (no plate overlap with test by construction; checked again here)
  dev        : prepared Fair val (10k), minus images sharing a plate with train or test
  holdout    : Fair 'validation' items never prepared (never decoded by any pipeline step) -> final test.
               Only paths + SHA-256 of the *file bytes* are recorded; nothing is decoded here.
  test       : Fair test -> "exposed_test"

Outputs (refuses to overwrite):
  data/clean/manifest.json           counts, seeds, exclusion reasons, sha256 of every list file
  data/clean/<ds>/<split>.txt        detector image path lists (absolute) for ultralytics yaml
  data/clean/<ds>/<split>.names      recognizer source-image names (one per line)
  data/clean/<ds>/det.yaml           ultralytics yaml: train=train_core, val=dev (test intentionally absent)
  data/clean/ccpd/holdout.tsv        relpath \t sha256  (final test, sealed)
"""
import argparse, hashlib, json, os, re, sys, time
from collections import defaultdict

DEV_SCENES = ["35", "49", "56", "60", "65"]  # CRPD train scenes with single+double+multi; ~4.9k images
SEED = 20261120
ROOT = os.path.abspath(".").replace("\\", "/")


def rec_rows(prep, split):
    rows = []
    for line in open(f"{prep}/rec/{split}.tsv", encoding="utf-8"):
        t = line.rstrip("\n").split("\t")
        if len(t) >= 3 and t[1]:
            rows.append(t)
    return rows


def imgs(prep, split):
    return sorted(e.name for e in os.scandir(f"{prep}/det/images/{split}") if e.name.endswith(".jpg"))


def plates_by_img(rows):
    d = defaultdict(set)
    for t in rows:
        d[t[-1]].add(t[1])
    return d


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def crpd(out):
    prep = "data/crpd_prep"
    tr_imgs = imgs(prep, "train")
    pb = {s: plates_by_img(rec_rows(prep, s)) for s in ("train", "test")}
    test_plates = set().union(*pb["test"].values())
    nd = json.load(open("outputs/reports/neardup_crpd.json", encoding="utf-8"))
    nd_test = {p["a"].split("/", 1)[1] for p in nd["cross_split_pairs"]
               if p["cls"] != "weak" and p["pair"] == "train+test"}
    scene = lambda n: re.match(r"[a-z]+_(\d+)_", n).group(1)
    reasons = defaultdict(list)
    core, dev = [], []
    for n in tr_imgs:
        if pb["train"][n] & test_plates:
            reasons["plate_in_test"].append(n); continue
        if n in nd_test:
            reasons["near_duplicate_of_test"].append(n); continue
        (dev if scene(n) in DEV_SCENES else core).append(n)
    core_plates = set().union(*(pb["train"][n] for n in core))
    dev2 = []
    for n in dev:
        if pb["train"][n] & core_plates:
            reasons["dev_plate_in_train_core"].append(n)
        else:
            dev2.append(n)
    write(out, "crpd", prep, {"train_core": core, "dev": dev2})
    return dict(source_train_images=len(tr_imgs), train_core=len(core), dev=len(dev2), dev_scenes=DEV_SCENES,
                excluded={k: len(v) for k, v in reasons.items()}, excluded_lists=dict(reasons),
                official_val="unused", test="exposed_test (official CRPD test, %d images)" % len(imgs(prep, "test")))


def ccpd(out, data_root):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from lpr.common import parse_ccpd_name
    prep = "data/ccpd_prep"
    rows = {s: rec_rows(prep, s) for s in ("train", "val", "test")}
    pb = {s: plates_by_img(rows[s]) for s in rows}
    P = {s: set().union(*pb[s].values()) for s in rows}
    assert not (P["train"] & P["test"]), "CCPD-Fair train/test plate overlap"
    nd = json.load(open("outputs/reports/neardup_ccpd.json", encoding="utf-8"))
    nd_val_test = {p["a"].split("/", 1)[1] for p in nd["cross_split_pairs"]
                   if p["cls"] != "weak" and p["pair"] == "val+test"}
    reasons = defaultdict(list)
    dev = []
    for n in imgs(prep, "val"):
        if pb["val"][n] & P["test"]:
            reasons["dev_plate_in_test"].append(n)
        elif pb["val"][n] & P["train"]:
            reasons["dev_plate_in_train"].append(n)
        elif n in nd_val_test:
            reasons["dev_exact_dup_of_test"].append(n)
        else:
            dev.append(n)
    core = imgs(prep, "train")
    write(out, "ccpd", prep, {"train_core": core, "dev": dev})

    # sealed holdout: Fair 'validation' items that prepare_ccpd.py (seed 0, --max-val 10000) did NOT prepare
    import random
    val_rel = [l.strip().split(";")[0] for l in open("data/splits/splits/CCPD-Fair.txt", encoding="utf-8")
               if l.strip().endswith(";validation")]
    rng = random.Random(0)
    for s in ("train", "val", "test"):  # replay prepare_ccpd's shuffle order exactly
        lst = [l.strip().split(";")[0] for l in open("data/splits/splits/CCPD-Fair.txt", encoding="utf-8")
               if l.strip().endswith({"train": ";training", "val": ";validation", "test": ";testing"}[s])]
        rng.shuffle(lst)
        if s == "val":
            used = set(lst[:10000])
    assert used <= set(val_rel)
    seen_plates = P["train"] | P["val"] | P["test"]
    seen_sizes = defaultdict(list)
    for s in ("train", "val", "test"):
        for e in os.scandir(f"{prep}/det/images/{s}"):
            seen_sizes[e.stat().st_size].append(e.path)
    seen_hash = {}
    hold, hrows = [], []
    for k, rel in enumerate(sorted(set(val_rel) - used)):
        sub = rel.split("/")[0]
        p = os.path.join(data_root, "ccpd2020/CCPD2020" if sub == "ccpd_green" else "ccpd2019/CCPD2019", rel)
        info = parse_ccpd_name(p)  # filename only, no image decode
        if info is None or not os.path.exists(p):
            reasons["holdout_unparsable_or_missing"].append(rel); continue
        if info["text"] in seen_plates:
            reasons["holdout_plate_seen"].append(rel); continue
        sz = os.path.getsize(p)
        if sz in seen_sizes:  # byte-level check only against same-size prepared files
            h = sha(p)
            for q in seen_sizes[sz]:
                if q not in seen_hash:
                    seen_hash[q] = sha(q)
                if seen_hash[q] == h:
                    reasons["holdout_exact_dup_of_prepared"].append(rel); break
            else:
                hold.append(rel); hrows.append(f"{rel}\t{h}"); continue
            continue
        hold.append(rel); hrows.append(f"{rel}\t{sha(p)}")
        if k % 10000 == 0:
            print("holdout scan", k, flush=True)
    seen_plates |= set()
    open(f"{out}/ccpd/holdout.tsv", "x", encoding="utf-8").write("\n".join(hrows) + "\n")
    subs = defaultdict(int)
    for r in hold:
        subs[r.split("/")[0]] += 1
    return dict(train_core=len(core), dev=len(dev), holdout=len(hold), holdout_subsets=dict(subs),
                excluded={k: len(v) for k, v in reasons.items()},
                excluded_lists={k: v for k, v in reasons.items() if not k.startswith("holdout")},
                test="exposed_test (CCPD-Fair test, %d images)" % len(imgs(prep, "test")),
                holdout_note="base+green only: cannot evaluate tilt/rotate/challenge claims")


def write(out, ds, prep, splits):
    os.makedirs(f"{out}/{ds}", exist_ok=True)
    src = {"train_core": "train", "dev": "val" if ds == "ccpd" else "train"}
    for name, lst in splits.items():
        base = f"{ROOT}/{prep}/det/images/{src[name]}"
        open(f"{out}/{ds}/{name}.txt", "x").write("\n".join(f"{base}/{n}" for n in lst) + "\n")
        open(f"{out}/{ds}/{name}.names", "x").write("\n".join(lst) + "\n")
    open(f"{out}/{ds}/det.yaml", "x").write(
        f"path: {ROOT}/{out}/{ds}\ntrain: train_core.txt\nval: dev.txt\n"
        "# test intentionally absent: clean protocol never evaluates test during development\n"
        "kpt_shape: [4, 3]\nflip_idx: [1, 0, 3, 2]\nnames:\n  0: plate\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/clean")
    ap.add_argument("--data-root", default="data")
    a = ap.parse_args()
    if os.path.exists(f"{a.out}/manifest.json"):
        sys.exit(f"{a.out}/manifest.json exists: splits are frozen; do not regenerate")
    os.makedirs(a.out, exist_ok=True)
    m = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), seed=SEED, crpd=crpd(a.out), ccpd=ccpd(a.out, a.data_root))
    m["files"] = {os.path.relpath(os.path.join(d, f), a.out).replace("\\", "/"): sha(os.path.join(d, f))
                  for d, _, fs in os.walk(a.out) for f in sorted(fs) if f != "manifest.json"}
    json.dump(m, open(f"{a.out}/manifest.json", "x", encoding="utf-8"), ensure_ascii=False, indent=1)
    for ds in ("crpd", "ccpd"):
        print(ds, {k: v for k, v in m[ds].items() if k != "excluded_lists"})


if __name__ == "__main__":
    main()
