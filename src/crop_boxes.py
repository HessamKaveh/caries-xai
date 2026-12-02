"""Recover the frame coordinates of every crop made by make_crops.py.

make_crops.py did not store crop positions. It is deterministic given its seed,
so this script replays the same random draws without writing images and
records (x0, y0) of each 256 px window in the 1280 px frame. Run with
--verify to check that the replayed windows reproduce the saved crops.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from common import CARIES_IDS9, DATA, read_yolo_seg
from make_crops import CROP, LONG, OUT, clip_box, rasterise


def replay(seed=0, max_pos=8, n_hard=3, n_rand=2):
    rng = np.random.default_rng(seed)
    meta = pd.read_csv(DATA / "meta.csv")
    rows = []
    for r in tqdm(meta.itertuples(), total=len(meta), desc="replay"):
        img = cv2.imread(r.image)
        s = LONG / max(img.shape[:2])
        if abs(s - 1) > 1e-3:  # same resize as make_crops, so the frame size matches exactly
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        polys = read_yolo_seg(Path(r.label))
        cm = rasterise(polys, w, h, CARIES_IDS9)
        cands = []
        car = [p for c, p in polys if c in CARIES_IDS9]
        rng.shuffle(car)
        for p in car[:max_pos]:
            px = p * [w, h]; (x0, y0), (x1, y1) = px.min(0), px.max(0)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            jx = rng.uniform(-1, 1) * max(0, (CROP - (x1 - x0)) / 2 - 8)
            jy = rng.uniform(-1, 1) * max(0, (CROP - (y1 - y0)) / 2 - 8)
            cands.append((cx + jx, cy + jy))
        other = [p for c, p in polys if c not in CARIES_IDS9]
        rng.shuffle(other)
        nh = 0
        for p in other:
            if nh >= n_hard:
                break
            c = (p * [w, h]).mean(0)
            x0, y0 = clip_box(*c, w, h)
            if cm[y0:y0 + CROP, x0:x0 + CROP].sum() == 0:
                cands.append(tuple(c)); nh += 1
        nr, tries = 0, 0
        while nr < n_rand and tries < 50:
            tries += 1
            cx, cy = rng.uniform(CROP / 2, w - CROP / 2), rng.uniform(CROP / 2, h - CROP / 2)
            x0, y0 = clip_box(cx, cy, w, h)
            if cm[y0:y0 + CROP, x0:x0 + CROP].sum() == 0:
                cands.append((cx, cy)); nr += 1
        for k, (cx, cy) in enumerate(cands):
            x0, y0 = clip_box(cx, cy, w, h)
            rows.append({"crop": f"{r.stem}_{k:02d}", "stem": r.stem, "x0": x0, "y0": y0,
                         "frame_w": w, "frame_h": h, "image": r.image})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", type=int, default=200, help="number of crops to check pixel-wise")
    a = ap.parse_args()
    boxes = replay()
    saved = pd.read_csv(DATA / "crops" / "crops.csv")
    assert list(boxes.crop) == list(saved.crop), "replayed crop list differs from crops.csv"
    rng = np.random.default_rng(1)
    errs = []
    for i in rng.choice(len(boxes), size=min(a.verify, len(boxes)), replace=False):
        b = boxes.iloc[i]
        img = cv2.imread(b.image)
        if img.shape[1] != b.frame_w or img.shape[0] != b.frame_h:
            img = cv2.resize(img, (b.frame_w, b.frame_h), interpolation=cv2.INTER_AREA)
        ci = cv2.resize(img[b.y0:b.y0 + CROP, b.x0:b.x0 + CROP], (OUT, OUT), interpolation=cv2.INTER_AREA)
        ref = cv2.imread(str(DATA / "crops" / "img" / f"{b.crop}.jpg"))
        errs.append(float(np.abs(ci.astype(float) - ref.astype(float)).mean()))
    print(f"verified {len(errs)} crops: mean abs pixel diff {np.mean(errs):.2f}, max {np.max(errs):.2f} (JPEG q95 noise ~1)")
    out = Path(__file__).resolve().parents[1] / "results" / "evidence"
    out.mkdir(parents=True, exist_ok=True)
    boxes.drop(columns="image").to_csv(out / "crop_boxes.csv", index=False)


if __name__ == "__main__":
    main()
