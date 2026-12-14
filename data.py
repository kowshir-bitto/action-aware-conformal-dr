"""Crop the black fundus border, cache 512x512 images and create one stratified split.

Mild NPDR (6 images) is merged into Moderate NPDR, giving 6 ordinal grades.
Split: train 60% / val 10% (checkpointing + temperature scaling) / pool 30%
(held out; repeatedly re-split into calibration and test sets for conformal prediction).
"""
import glob
import os

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import CACHE, OUT, SEED, SPLITS

SRC = "../paraguay"
FOLDER_TO_GRADE = {
    "1. No DR signs": 0,
    "2. Mild (or early) NPDR": 1,
    "3. Moderate NPDR": 1,
    "4. Severe NPDR": 2,
    "5. Very Severe NPDR": 3,
    "6. PDR": 4,
    "7. Advanced PDR": 5,
}


def crop_fundus(img, thresh=15):
    """Crop to the bounding box of the illuminated retina, then pad to a square."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray > thresh)
    if len(xs) == 0:
        return img
    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = img.shape[:2]
    s = max(h, w)
    pad = np.zeros((s, s, 3), dtype=img.dtype)
    pad[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return pad


def main():
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for folder, grade in FOLDER_TO_GRADE.items():
        for f in sorted(glob.glob(os.path.join(SRC, folder, "*.jpg"))):
            img_id = int(os.path.splitext(os.path.basename(f))[0])
            out = os.path.join(CACHE, f"{img_id}.png")
            if not os.path.exists(out):
                img = cv2.resize(crop_fundus(cv2.imread(f)), (512, 512), interpolation=cv2.INTER_AREA)
                cv2.imwrite(out, img)
            rows.append({"id": img_id, "src": f, "path": out, "orig_class": folder, "grade": grade})

    df = pd.DataFrame(rows).sort_values("id").reset_index(drop=True)
    rest, pool = train_test_split(df, test_size=0.30, stratify=df.grade, random_state=SEED)
    train, val = train_test_split(rest, test_size=1 / 7, stratify=rest.grade, random_state=SEED)
    df["split"] = ""
    df.loc[train.index, "split"] = "train"
    df.loc[val.index, "split"] = "val"
    df.loc[pool.index, "split"] = "pool"
    df.to_csv(SPLITS, index=False)
    print(df.groupby(["grade", "split"]).size().unstack())


if __name__ == "__main__":
    main()
