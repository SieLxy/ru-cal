"""Recognizer dataset with corner-jitter / photometric augmentation and province-balanced sampling."""
import os, random
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from .common import CHAR2IDX, PLATE_W, PLATE_H, imread
from .models import MAX_LEN


def strong_degrade(im, rng):
    """Heavier corruption mix aimed at CCPD blur / db / challenge conditions (motion & defocus blur, low
    resolution, dark or over-exposed lighting, JPEG artefacts, partial occlusion). All randomness comes from
    `rng` (np.random.RandomState), so a fixed rng gives a reproducible degraded copy of a validation set."""
    h, w = im.shape[:2]
    j = 0.06  # corner jitter (keypoint-detector error)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + rng.uniform(-j, j, (4, 2)).astype(np.float32) * np.float32([w, h])
    im = cv2.warpPerspective(im, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REPLICATE)
    if rng.rand() < 0.6:  # lighting: gain/bias, then gamma (dark night / over-exposure)
        im = np.clip(im.astype(np.float32) * rng.uniform(0.3, 1.6) + rng.uniform(-50, 50), 0, 255)
        im = (255.0 * (im / 255.0) ** rng.uniform(0.6, 2.2)).astype(np.uint8)
    if rng.rand() < 0.5:  # blur
        k = int(rng.choice([3, 5, 7, 9, 11, 13]))
        if rng.rand() < 0.4:
            im = cv2.GaussianBlur(im, (k, k), 0)
        else:  # motion blur
            ker = np.zeros((k, k), np.float32); ker[k // 2, :] = 1.0 / k
            rot = cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), float(rng.uniform(0, 180)), 1)
            im = cv2.filter2D(im, -1, cv2.warpAffine(ker, rot, (k, k)))
    if rng.rand() < 0.4:  # low resolution
        s = rng.uniform(0.2, 0.6)
        im = cv2.resize(cv2.resize(im, (max(8, int(w * s)), max(4, int(h * s))), interpolation=cv2.INTER_AREA), (w, h))
    if rng.rand() < 0.3:  # sensor noise
        im = np.clip(im.astype(np.float32) + rng.randn(*im.shape) * rng.uniform(2, 15), 0, 255).astype(np.uint8)
    if rng.rand() < 0.3:  # JPEG artefacts
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, int(rng.randint(10, 50))])
        if ok:
            im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if rng.rand() < 0.15:  # partial occlusion (dirt / frame): small block, at most ~1 character wide
        bw, bh = int(rng.uniform(0.05, 0.12) * w), int(rng.uniform(0.2, 0.6) * h)
        x0, y0 = int(rng.randint(0, w - bw)), int(rng.randint(0, h - bh))
        im = im.copy(); im[y0:y0 + bh, x0:x0 + bw] = rng.randint(0, 256, 3)
    return im


MIN_LEN = 7  # train_rec --min-len lowers it for variable-length (HK / Macau) recognizers


class RecDataset(Dataset):
    """tsv columns: file, text, subset, ... ; images are rectified PLATE_W x PLATE_H crops.
    aug: "base" (original recipe) or "strong" (strong_degrade) for training;
    degrade_seed: if set (and train=False), every item gets a deterministic strong_degrade with
    RandomState(degrade_seed, index) and its subset is suffixed "_deg" (degraded validation copy)."""
    def __init__(self, root, split, train=False, limit=0, names=None, aug="base", degrade_seed=None):
        """names: optional set of source-image names (last tsv column) to keep (clean-protocol splits)."""
        if aug not in ("base", "strong"):
            raise ValueError(f"aug must be base or strong, got {aug}")
        self.dir = os.path.join(root, split)
        self.train = train
        self.aug = aug
        self.degrade_seed = degrade_seed
        self.rows = []
        for line in open(os.path.join(root, split + ".tsv"), encoding="utf-8"):
            t = line.rstrip("\n").split("\t")
            if len(t) >= 3 and t[1] and all(c in CHAR2IDX for c in t[1]) and MIN_LEN <= len(t[1]) <= MAX_LEN:
                if names is not None and t[-1] not in names:
                    continue
                self.rows.append(t)
        if limit:
            self.rows = self.rows[:limit]

    def __len__(self):
        return len(self.rows)

    def sample_weights(self):
        """Inverse-frequency weights over the province character (slot 0)."""
        from collections import Counter
        c = Counter(r[1][0] for r in self.rows)
        return [1.0 / np.sqrt(c[r[1][0]]) for r in self.rows]

    def augment(self, im):
        h, w = im.shape[:2]
        # corner jitter (simulates keypoint-detector error)
        j = 0.04
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = src + np.random.uniform(-j, j, (4, 2)).astype(np.float32) * np.float32([w, h])
        M = cv2.getPerspectiveTransform(src, dst)
        im = cv2.warpPerspective(im, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        if random.random() < 0.5:  # photometric
            im = np.clip(im.astype(np.float32) * random.uniform(0.5, 1.5) + random.uniform(-40, 40), 0, 255).astype(np.uint8)
        if random.random() < 0.3:  # blur
            k = random.choice([3, 5, 7])
            if random.random() < 0.5:
                im = cv2.GaussianBlur(im, (k, k), 0)
            else:  # motion blur
                ker = np.zeros((k, k), np.float32); ker[k // 2, :] = 1.0 / k
                im = cv2.filter2D(im, -1, cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), random.uniform(0, 180), 1), (k, k)))
        if random.random() < 0.3:  # low-res
            s = random.uniform(0.3, 0.7)
            im = cv2.resize(cv2.resize(im, (int(w * s), int(h * s))), (w, h))
        if random.random() < 0.3:
            im = np.clip(im.astype(np.float32) + np.random.randn(*im.shape) * random.uniform(2, 12), 0, 255).astype(np.uint8)
        return im

    def __getitem__(self, i):
        t = self.rows[i]
        p = t[0] if os.path.isabs(t[0]) else os.path.join(self.dir, t[0])
        im = imread(p)
        if im is None:
            im = np.zeros((PLATE_H, PLATE_W, 3), np.uint8)
        if im.shape[:2] != (PLATE_H, PLATE_W):
            im = cv2.resize(im, (PLATE_W, PLATE_H))
        sub = t[2]
        if self.train:
            if self.aug == "strong" and random.random() < 0.7:
                im = strong_degrade(im, np.random.RandomState(random.getrandbits(32)))
            else:  # strong recipe keeps 30% of samples on the base recipe so clean plates stay in-distribution
                im = self.augment(im)
        elif self.degrade_seed is not None:
            im = strong_degrade(im, np.random.RandomState([self.degrade_seed, i]))
            sub = sub + "_deg"
        x = torch.from_numpy(im[:, :, ::-1].copy()).permute(2, 0, 1).float().div_(255).sub_(0.5).div_(0.5)
        text = t[1]
        tgt = [CHAR2IDX[c] for c in text] + [0] * (MAX_LEN - len(text))
        return x, torch.tensor(tgt), len(text), text, sub


def collate(b):
    xs, tg, ln, tx, sub = zip(*b)
    return torch.stack(xs), torch.stack(tg), torch.tensor(ln), list(tx), list(sub)
