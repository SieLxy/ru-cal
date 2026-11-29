"""Train the keypoint plate detector (YOLO11-pose: box + 4 corners TL,TR,BR,BL).
  python scripts/train_det.py --data data/ccpd_prep/det/ccpd.yaml --model yolo11n-pose.pt --epochs 60 --batch 32 --name det_y11n
Note: fliplr is disabled because mirroring would turn plate text into invalid characters; flip_idx is
still provided in the yaml for completeness.
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lpr import paths
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/ccpd_prep/det/ccpd.yaml")
ap.add_argument("--model", default="yolo11n-pose.pt")
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--name", default="det_y11n")
ap.add_argument("--fraction", type=float, default=1.0)
ap.add_argument("--lr0", type=float, default=0.01, help="initial lr (fine-tuning: use ~0.001)")
ap.add_argument("--warmup-epochs", type=float, default=3.0)
ap.add_argument("--no-cache-write", type=int, default=0,
                help="1 = never write ultralytics *.cache files next to the labels (keeps data/ read-only)")
a = ap.parse_args()

if a.no_cache_write:
    import ultralytics.data.dataset as _ds
    def _no_write(prefix, path, x, version):
        x["version"] = version  # the caller expects this key even when nothing is written
    _ds.save_dataset_cache_file = _no_write

if __name__ == "__main__":
    fam = paths.yolo_family(a.model)
    out = paths.new_run_dir("det", fam, a.name)
    paths.write_manifest(out, task="det", family=fam, name=a.name, args=vars(a), status="running",
                         started=paths.now(), finished=None)
    model = YOLO(a.model)
    model.train(data=a.data, epochs=a.epochs, batch=a.batch, imgsz=a.imgsz, workers=a.workers,
                project=os.path.dirname(out), name=a.name, exist_ok=True, fliplr=0.0, mosaic=1.0, degrees=10.0,
                perspective=0.0005, close_mosaic=5, fraction=a.fraction, cos_lr=True, patience=20,
                cache=False, amp=True, plots=True, lr0=a.lr0, warmup_epochs=a.warmup_epochs)
    paths.write_manifest(out, status="done", finished=paths.now(), weights=os.path.join(out, "weights", "best.pt"))
