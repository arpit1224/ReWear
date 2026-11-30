"""
DAMAGE ESTIMATION
=================
    Damage % = (total defect pixel area / total garment pixel area) x 100

* Garment area  = number of pixels in the garment segmentation mask.
* Defect area   = number of pixels in the UNION of all hole/stain masks, so where
                  two masks overlap (e.g. a stain around a hole, or two touching
                  stains) the shared pixels are counted ONCE.
* Each defect mask is clipped to the garment, so detections on the table are ignored.

IMPORTANT: these are pixel areas measured on the image at the working resolution
(1280 px long side). They are an image-based estimate, NOT a physical measurement
in cm^2: folds, perspective and camera distance all affect pixel counts. The ratio
(damage %) is much less sensitive to camera distance than the raw pixel counts.
"""
from dataclasses import dataclass, field

import numpy as np

ROWS = ("top", "middle", "bottom")
COLS = ("left", "center", "right")


@dataclass
class Defect:
    id: int
    cls: str                    # "hole" or "stain"
    confidence: float           # 0..1, from the YOLO model
    mask: np.ndarray            # bool array (working resolution)
    box: tuple                  # (x1, y1, x2, y2) in pixels
    area_px: int = 0            # pixels after clipping to the garment
    area_pct: float = 0.0       # area_px / garment area * 100
    centroid: tuple = (0, 0)
    location: str = ""          # e.g. "middle left" (same vocabulary as the dataset labels)
    low_confidence: bool = False

    def to_dict(self):
        return {
            "id": self.id, "class": self.cls, "confidence": round(self.confidence, 3),
            "low_confidence": self.low_confidence, "area_px": self.area_px,
            "area_pct_of_garment": round(self.area_pct, 4),
            "location": self.location,
            "centroid_xy": [int(self.centroid[0]), int(self.centroid[1])],
            "box_xyxy": [int(v) for v in self.box],
        }


@dataclass
class ViewDamage:
    view: str
    garment_mask: np.ndarray        # uint8 0/1, holes included
    garment_px: int
    defects: list                   # kept Defect objects
    discarded: list = field(default_factory=list)   # (reason, class, confidence)

    def union_mask(self, keep=lambda d: True):
        u = np.zeros(self.garment_mask.shape, bool)
        for d in self.defects:
            if keep(d):
                u |= d.mask
        return u

    def defect_px(self, keep=lambda d: True):
        return int(self.union_mask(keep).sum())

    def damage_pct(self, keep=lambda d: True):
        return 100.0 * self.defect_px(keep) / self.garment_px if self.garment_px else 0.0

    def summary(self):
        per_class = {}
        for c in sorted({d.cls for d in self.defects}):
            per_class[c] = {
                "count": sum(d.cls == c for d in self.defects),
                "area_px": self.defect_px(lambda d, c=c: d.cls == c),
            }
        total = self.defect_px()
        overlap = sum(d.area_px for d in self.defects) - total
        return {
            "view": self.view,
            "garment_area_px": self.garment_px,
            "total_defect_area_px": total,
            "overlap_counted_once_px": overlap,
            "damage_pct": round(self.damage_pct(), 4),
            "per_class": per_class,
            "defects": [d.to_dict() for d in self.defects],
            "discarded_detections": self.discarded,
        }


def _location(cx, cy, garment_mask):
    """Describe where a defect is, on a 3x3 grid over the garment's bounding box
    (image orientation - garments in the dataset are often photographed sideways)."""
    ys, xs = np.nonzero(garment_mask)
    if len(xs) == 0:
        return "unknown"
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    col = COLS[min(2, int(3 * (cx - x0) / max(1, x1 - x0 + 1)))]
    row = ROWS[min(2, int(3 * (cy - y0) / max(1, y1 - y0 + 1)))]
    return f"{row} {col}"


def measure_damage(view, garment_mask, detections, det_cfg):
    """
    detections: list of dicts {cls, confidence, mask (bool), box} from the detector.
    Returns a ViewDamage with every defect clipped to the garment and measured.
    """
    garment = garment_mask.astype(bool).copy()
    # A hole shows the table through the fabric, so the garment segmentation may
    # have left a gap there. The hole is still part of the garment's area.
    for det in detections:
        if det["cls"] == "hole":
            overlap = (det["mask"] & garment).sum() / max(1, det["mask"].sum())
            near = _touches(det["mask"], garment)
            if overlap >= det_cfg["min_garment_overlap"] or near:
                garment |= det["mask"]

    garment_px = int(garment.sum())
    kept, discarded = [], []
    for det in detections:
        raw = det["mask"].astype(bool)
        clipped = raw & garment
        raw_px, px = int(raw.sum()), int(clipped.sum())
        if raw_px == 0 or px / raw_px < det_cfg["min_garment_overlap"]:
            discarded.append({"reason": "mostly outside the garment", "class": det["cls"],
                              "confidence": round(det["confidence"], 3)})
            continue
        if px < det_cfg["min_defect_pixels"]:
            discarded.append({"reason": f"smaller than {det_cfg['min_defect_pixels']} px", "class": det["cls"],
                              "confidence": round(det["confidence"], 3)})
            continue
        ys, xs = np.nonzero(clipped)
        cx, cy = float(xs.mean()), float(ys.mean())
        kept.append(Defect(
            id=len(kept) + 1, cls=det["cls"], confidence=float(det["confidence"]), mask=clipped,
            box=tuple(det["box"]), area_px=px,
            area_pct=100.0 * px / garment_px if garment_px else 0.0,
            centroid=(cx, cy), location=_location(cx, cy, garment),
            low_confidence=det["confidence"] < det_cfg["conf_confident"],
        ))
    return ViewDamage(view=view, garment_mask=garment.astype(np.uint8), garment_px=garment_px,
                      defects=kept, discarded=discarded)


def _touches(mask_a, mask_b, pad=3):
    """True if mask_a lies within `pad` pixels of mask_b (a hole at the garment edge)."""
    import cv2
    grown = cv2.dilate(mask_b.astype(np.uint8), np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
    return bool((mask_a & grown.astype(bool)).any())


def combine_views(views, views_cfg, keep=lambda d: True, area_scale=1.0):
    """
    Combine front and back into one garment-level damage %.

    The front photo shows the front panel and the back photo the back panel, so
    they image DIFFERENT pieces of fabric: a defect in one view is not the same
    pixels as a defect in the other, and summing them does not double-count.
    (Exception: a hole through both layers appears in both - but then both layers
    really are damaged.) Within each view, overlapping masks are counted once.

    area_weighted: sum(defect px) / sum(garment px)    [default]
    worst_view   : the higher of the per-view percentages
    """
    if not views:
        return 0.0
    if views_cfg["combine"] == "worst_view" or len(views) == 1:
        return max(v.damage_pct(keep) * area_scale for v in views)
    defect = sum(v.defect_px(keep) for v in views) * area_scale
    garment = sum(v.garment_px for v in views)
    return 100.0 * defect / garment if garment else 0.0
