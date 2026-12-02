"""Run the lesion segmentation tool (YOLO11n-seg, unified 4-class) on the
validation and test photos and summarise its output inside every crop window.

Per crop:
  tool_conf  - highest confidence of a predicted caries mask that touches the window (0 if none)
  tool_frac  - fraction of the window covered by caries masks with confidence >= 0.25
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO

from common import DATA, ROOT
from make_crops import CROP

CARIES_ID4 = 3
OUT = ROOT / "results" / "evidence"


def conf_map(model, image, shape):
    """Per-pixel max caries confidence over predicted masks, at frame resolution."""
    res = model.predict(image, imgsz=1024, conf=0.05, iou=0.6, max_det=300, retina_masks=True, verbose=False)[0]
    cmap = np.zeros(shape, np.float32)
    if res.masks is None:
        return cmap
    cls = res.boxes.cls.cpu().numpy().astype(int)
    conf = res.boxes.conf.cpu().numpy()
    masks = res.masks.data.cpu().numpy() > 0.5
    for m, c, p in zip(masks, cls, conf):
        if c == CARIES_ID4:
            assert m.shape == shape, (m.shape, shape)
            np.maximum(cmap, m * p, out=cmap)
    return cmap


def main():
    crops = pd.read_csv(DATA / "crops" / "crops.csv")
    boxes = pd.read_csv(OUT / "crop_boxes.csv")
    meta = pd.read_csv(DATA / "meta.csv").set_index("stem")
    df = crops.merge(boxes, on=["crop", "stem"])
    df = df[df.split.isin(["val", "test"])]
    model = YOLO(str(ROOT / "weights" / "yolo4_yolo11n-seg_1024.pt"))
    rows = []
    for stem, g in tqdm(df.groupby("stem"), desc="lesion tool"):
        h, w = int(g.frame_h.iloc[0]), int(g.frame_w.iloc[0])
        cmap = conf_map(model, meta.loc[stem, "image"], (h, w))
        for r in g.itertuples():
            win = cmap[r.y0:r.y0 + CROP, r.x0:r.x0 + CROP]
            rows.append({"crop": r.crop, "tool_conf": float(win.max()),
                         "tool_frac": float((win >= 0.25).mean())})
    pd.DataFrame(rows).to_csv(OUT / "lesion_tool.csv", index=False)
    print(f"wrote {len(rows)} crops")


if __name__ == "__main__":
    main()
