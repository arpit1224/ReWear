"""
Reading manual annotations
==========================
CVAT ("COCO 1.0" export) and Roboflow ("COCO Segmentation" export) both produce a
COCO JSON file. Shapes can be stored as:
  * polygons  - list of [x1, y1, x2, y2, ...]        (polygon tool, SAM tool)
  * RLE masks - {"counts": ..., "size": [h, w]}      (brush tool in CVAT)
This module turns both into binary masks and into polygons for YOLO labels.
"""
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def load_coco(path):
    with open(path, "r", encoding="utf-8") as f:
        coco = json.load(f)
    cats = {c["id"]: c["name"].strip().lower() for c in coco["categories"]}
    anns = defaultdict(list)
    for a in coco["annotations"]:
        anns[a["image_id"]].append(a)
    images = []
    for im in coco["images"]:
        images.append({
            "id": im["id"], "file_name": Path(im["file_name"]).name,
            "width": im["width"], "height": im["height"],
            "annotations": [dict(a, category=cats[a["category_id"]]) for a in anns[im["id"]]],
        })
    return images, sorted(set(cats.values()))


def _decode_rle(seg, h, w):
    counts = seg["counts"]
    if isinstance(counts, str):  # compressed RLE (Roboflow / pycocotools)
        from pycocotools import mask as mask_utils
        return mask_utils.decode({"counts": counts.encode(), "size": seg["size"]}).astype(bool)
    flat = np.zeros(h * w, np.uint8)  # uncompressed RLE (CVAT brush): alternating 0-runs and 1-runs
    pos, val = 0, 0
    for run in counts:
        flat[pos:pos + run] = val
        pos += run
        val = 1 - val
    return flat.reshape((w, h)).T.astype(bool)  # COCO RLE is column-major


def annotation_mask(ann, h, w):
    seg = ann.get("segmentation")
    if isinstance(seg, dict):
        return _decode_rle(seg, h, w)
    mask = np.zeros((h, w), np.uint8)
    for poly in seg or []:
        pts = np.asarray(poly, np.float32).reshape(-1, 2)
        if len(pts) >= 3:
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    return mask.astype(bool)


def annotation_polygons(ann, h, w, min_points=3):
    """Polygons in pixel coordinates (list of Nx2 arrays). RLE masks are traced into polygons."""
    seg = ann.get("segmentation")
    if isinstance(seg, dict):
        m = _decode_rle(seg, h, w).astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [c.reshape(-1, 2).astype(np.float32) for c in contours if len(c) >= min_points]
    out = []
    for poly in seg or []:
        pts = np.asarray(poly, np.float32).reshape(-1, 2)
        if len(pts) >= min_points:
            out.append(pts)
    return out


def yolo_polygons_to_mask(label_lines, h, w, class_ids=None):
    """Rasterise YOLO-seg label lines ('cls x1 y1 x2 y2 ...', normalised) into one mask per line."""
    masks = []
    for line in label_lines:
        parts = line.split()
        if len(parts) < 7:
            continue
        cls = int(parts[0])
        if class_ids is not None and cls not in class_ids:
            continue
        pts = np.asarray(parts[1:], np.float32).reshape(-1, 2) * [w, h]
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
        masks.append((cls, m.astype(bool)))
    return masks
