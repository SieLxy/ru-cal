"""Common detector interface for the evaluation scripts.
  load_detector(path) -> det;  det.predict(img_bgr, imgsz, conf) -> (boxes xyxy [N,4], keypoints [N,4,2] or None, conf [N])
YOLO11-pose weights (*.pt) give boxes + 4 corners. RF-DETR checkpoints (*.pth) give boxes only (keypoints = None),
so they can only be used with box crops (eval_e2e --rectify box).
"""
import numpy as np


class YoloDet:
    has_kpt = True

    def __init__(self, path):
        from ultralytics import YOLO
        self.m = YOLO(path)

    def predict(self, img, imgsz=640, conf=0.25):
        r = self.m.predict(img, imgsz=imgsz, conf=conf, verbose=False)[0]
        kp = np.ascontiguousarray(r.keypoints.xy.cpu().numpy()) if r.keypoints is not None else None  # CPU: xy is a strided view
        return r.boxes.xyxy.cpu().numpy(), kp, r.boxes.conf.cpu().numpy()


class RFDETRDet:
    has_kpt = False

    def __init__(self, path):
        from rfdetr import RFDETR
        self.m = RFDETR.from_checkpoint(path)
        res = self.m.model_config.resolution
        self.res = res

    def predict(self, img, imgsz=None, conf=0.25):
        # RF-DETR resizes to its trained square resolution; imgsz is ignored (pass the training value for the record)
        d = self.m.predict(np.ascontiguousarray(img[:, :, ::-1]), threshold=conf, include_source_image=False)
        n = len(d)
        boxes = d.xyxy.astype(np.float32) if n else np.zeros((0, 4), np.float32)
        confs = d.confidence.astype(np.float32) if n else np.zeros((0,), np.float32)
        return boxes, None, confs


def load_detector(path):
    return RFDETRDet(path) if str(path).endswith(".pth") else YoloDet(path)
