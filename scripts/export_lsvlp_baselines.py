"""Export direct and conditional calibration models fitted on development data."""

import argparse
import hashlib
import json
from pathlib import Path
import pickle

from export_rucal import lin
from lsvlp_cache import FROZEN_CHOICES, RECOGNIZERS
import ru_cal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    expected = json.loads(FROZEN_CHOICES.read_text(encoding="utf-8"))
    with args.development_cache.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected["development_cache_sha256"]:
            raise ValueError("Development cache differs from the frozen paper cache")
        stream.seek(0)
        dev = pickle.load(stream)["recs"]

    exported = {}
    for recognizer in RECOGNIZERS:
        features, localized, correct, _, _ = ru_cal.table(dev, recognizer)
        eligible = localized == 1
        exported[recognizer] = {
            "joint": lin(ru_cal.lr().fit(features, correct)),
            "localization": lin(ru_cal.lr().fit(features[:, ru_cal.DC], localized)),
            "readability": lin(ru_cal.lr().fit(features[eligible][:, ru_cal.RC], correct[eligible])),
        }
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(exported, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
