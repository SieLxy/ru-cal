"""Convert the official LSV-LP test ZIP pairs to the existing end-to-end prep format."""

import argparse
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

from PIL import Image


SCENES = {"move2move": (43715, 152, 331), "move2static": (48627, 180, 0),
          "static2move": (26568, 89, 4)}
PROVINCES = "京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼"
FULL_PLATE = re.compile(rf"[{PROVINCES}][A-Z][A-Z0-9]{{4,5}}[A-Z0-9警学港澳挂使领临]")
FRAME_PATH = re.compile(r"(\w+)/(\d+)/frame(\d+)")


def plate_text(raw):
    if not isinstance(raw, str):
        raise ValueError("licNumber is not a string")
    text = raw.strip()
    if text[1:2] == "-":
        text = text[:1] + text[2:]
    elif text[2:3] == "-":
        text = text[:2] + text[3:]
    text = text.translate(str.maketrans("abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    return text if FULL_PLATE.fullmatch(text) else ""


def frame_index(archive, suffix):
    files = {}
    for entry in archive.infolist():
        if entry.is_dir():
            continue
        path = PurePosixPath(entry.filename)
        stem = str(path.with_suffix(""))
        if path.suffix != suffix or not FRAME_PATH.fullmatch(stem) or stem in files:
            raise ValueError(f"Unexpected or repeated archive entry: {entry.filename}")
        files[stem] = entry
    return files


def quad(record):
    pts = tuple(tuple(p) for p in record["licPoly"])
    if len(pts) != 4 or any(len(p) != 2 or not all(map(math.isfinite, p)) for p in pts):
        raise ValueError("Unexpected licPoly shape or coordinates")
    xs, ys = zip(*pts)
    if min(xs) == max(xs) or min(ys) == max(ys):
        return None
    area = sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(pts, pts[1:] + pts[:1]))
    if len(set(pts)) != 4 or area == 0:
        raise ValueError("Unexpected degenerate licPoly with a nonzero outer box")
    return pts


def yolo_row(pts):
    # The official test archives already store licPoly in normalized coordinates.
    xs, ys = zip(*pts)
    box = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2,
           max(xs) - min(xs), max(ys) - min(ys))
    corners = tuple(v for x, y in pts for v in (x, y, 2))
    return "0 " + " ".join(format(v, ".16g") for v in (*box, *corners))


def convert_scene(src, out, scene, frames, tsv, excluded):
    count = Counter()
    sizes = {}
    with ZipFile(src / "videos" / (scene + ".zip")) as images, \
            ZipFile(src / "jsons" / (scene + ".zip")) as labels:
        for archive in (images, labels):
            sizes[str(Path(archive.filename).relative_to(src))] = Path(archive.filename).stat().st_size
        jpg = frame_index(images, ".jpg")
        js = frame_index(labels, ".json")
        videos = {path.rsplit("/", 1)[0] for path in jpg}
        if jpg.keys() != js.keys() or any(not p.startswith(scene + "/") for p in jpg):
            raise ValueError(f"Unpaired or misfiled frames in {scene}")
        count.update(frames_raw=len(jpg), videos_raw=len(videos))
        video_used = set()
        by_number = lambda path: tuple(map(int, FRAME_PATH.fullmatch(path).groups()[1:]))
        for key in sorted(jpg, key=by_number):
            clip, frame = by_number(key)
            basename = key.replace("/", "_")
            video = f"{scene}/{clip}"
            records = json.loads(labels.read(js[key]))
            if not isinstance(records, dict) or any(not k.isdecimal() for k in records):
                raise ValueError(f"Unexpected tracking record structure: {key}")
            plates = [(quad(records[k]), plate_text(records[k]["licNumber"])) for k in sorted(records, key=int)]
            count["annotations_raw"] += len(plates)
            if any(pts is None for pts, _ in plates):
                count["excluded_frames"] += 1
                count["excluded_annotations"] += len(plates)
                count["zero_area_boxes"] += sum(pts is None for pts, _ in plates)
                excluded.write(f"{key}\tzero-area outer box\n")
                continue

            image_bytes = images.read(jpg[key])  # ZIP member CRC is checked by read().
            with Image.open(io.BytesIO(image_bytes)) as source:
                width, height = source.size
                if source.format != "JPEG":
                    raise ValueError(f"Unexpected image format: {key}")
            filename = basename + ".jpg"
            with (out / "det" / "images" / "test" / filename).open("xb") as dest:
                dest.write(image_bytes)
            with (out / "det" / "labels" / "test" / (basename + ".txt")).open("x", encoding="utf-8") as dest:
                for i, (pts, text) in enumerate(plates):
                    dest.write(yolo_row(pts) + "\n")
                    xs, ys = zip(*pts)
                    w, h = max(xs) - min(xs), max(ys) - min(ys)
                    tsv.write(f"{basename}_{i}.jpg\t{text}\t{scene}\t{w * width}\t{h * height}\t{filename}\n")
                    count["untranscribed" if not text else "transcribed"] += 1
                    count["out_of_frame_boxes"] += min(xs) < 0 or min(ys) < 0 or max(xs) > 1 or max(ys) > 1
            frames.write(f"{filename}\t{scene}\t{video}\t{frame}\t{len(image_bytes)}\t{hashlib.sha256(image_bytes).hexdigest()}\n")
            video_used.add(video)
            count["frames"] += 1
            count["empty_frames"] += not plates
            if count["frames"] % 5000 == 0:
                print(f"{scene}: prepared {count['frames']} frames", flush=True)
        count["videos"] = len(video_used)
    if (len(jpg), len(videos), count["excluded_frames"]) != SCENES[scene]:
        raise ValueError(f"{scene}: counts differ from the preregistered input")
    return dict(count), sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True)
    for path in ("det/images/test", "det/labels/test", "rec"):
        (out / path).mkdir(parents=True)
    stats, sizes = {}, {}
    with (out / "frames.tsv").open("x", encoding="utf-8") as frames, \
            (out / "rec" / "test.tsv").open("x", encoding="utf-8") as tsv, \
            (out / "excluded.tsv").open("x", encoding="utf-8") as excluded:
        for scene in SCENES:
            stats[scene], archive_sizes = convert_scene(args.source, out, scene, frames, tsv, excluded)
            sizes.update(archive_sizes)
    totals = Counter()
    for counts in stats.values():
        totals.update(counts)
    manifest = dict(source=str(args.source.resolve()), source_archive_bytes=sizes, by_scene=stats,
                    total=dict(totals), frame_manifest="frames.tsv", exclusions="excluded.tsv")
    with (out / "manifest.json").open("x", encoding="utf-8") as dest:
        json.dump(manifest, dest, indent=2, ensure_ascii=False)
    print(json.dumps(manifest["total"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
