"""Run the frozen detector and both recognizers on prepared LSV-LP frames."""

import argparse
import hashlib
import json
from pathlib import Path

import ru_cal


ROOT = Path(__file__).resolve().parents[1]
FROZEN_CHOICES = ROOT / "configs" / "lsvlp_frozen_choices.json"
RECOGNIZERS = ("struct", "ctc")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prep", type=Path, required=True)
    parser.add_argument("--det", type=Path, required=True)
    parser.add_argument("--struct", type=Path, required=True)
    parser.add_argument("--ctc", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prep = args.prep.resolve()
    frame_file = prep / "frames.tsv"
    with frame_file.open(encoding="utf-8") as frames:
        warmup_name = frames.readline().split("\t", 1)[0]
    if not warmup_name or Path(warmup_name).name != warmup_name:
        raise ValueError("Expected a frame basename in the first row of frames.tsv")

    model_paths = {"det": args.det, "struct": args.struct, "ctc": args.ctc}
    expected = json.loads(FROZEN_CHOICES.read_text(encoding="utf-8"))["weight_sha256"]
    for name, path in model_paths.items():
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected[name]:
            raise ValueError(f"{name}: checkpoint differs from the frozen paper checkpoint")

    ru_cal.RECS = {key: str(model_paths[key].resolve()) for key in RECOGNIZERS}
    ru_cal.TEST_SETS = [("lsvlp", str(prep), False)]
    options = argparse.Namespace(
        out=str(args.out), det=str(args.det.resolve()), recs=",".join(RECOGNIZERS),
        split="test", sets="lsvlp", limit=0,
        warmup_image=str(prep / "det" / "images" / "test" / warmup_name),
    )
    ru_cal.cmd_cache(options)


if __name__ == "__main__":
    main()
