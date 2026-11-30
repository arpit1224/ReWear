"""
DEFECT DETECTION (YOLO instance segmentation)
=============================================
Runs the trained YOLO segmentation model on the working-resolution image and
returns, for every detected defect: class, confidence, pixel mask and box.

The model only knows the classes it was trained on (hole, stain). It does not
detect pilling, fading, smell, broken zips, etc.
"""
from pathlib import Path

import numpy as np

from .config import pick_device


class DefectDetector:
    def __init__(self, weights, config):
        from ultralytics import YOLO

        weights = Path(weights)
        if not weights.exists():
            raise FileNotFoundError(
                f"Trained weights not found at {weights}.\n"
                "Train the model first (step4_train.py / the Colab notebook) and copy best.pt there."
            )
        self.model = YOLO(str(weights))
        self.cfg = config["detection"]
        self.device = pick_device(self.cfg["device"])
        names = {int(k): v for k, v in self.model.names.items()}
        expected = list(config["classes"])
        if self.model.task != "segment" or sorted(names.values()) != sorted(expected):
            # Refuse to run a model that was not trained for this task - this
            # prevents accidentally reporting e.g. COCO "person" detections as defects.
            raise ValueError(
                f"{weights.name} is a '{self.model.task}' model with classes {list(names.values())}; "
                f"expected a segmentation model trained on {expected}."
            )
        self.names = names

    def detect(self, image_bgr):
        """Returns a list of {cls, confidence, mask (bool HxW), box (x1,y1,x2,y2)}."""
        result = self.model.predict(
            image_bgr, imgsz=self.cfg["imgsz"], conf=self.cfg["conf_min"], iou=self.cfg["iou_nms"],
            retina_masks=True,      # masks at full input resolution (needed for accurate areas)
            device=self.device, verbose=False,
        )[0]
        if result.masks is None or len(result.boxes) == 0:
            return []
        masks = result.masks.data.cpu().numpy() > 0.5
        h, w = image_bgr.shape[:2]
        out = []
        for i in range(len(result.boxes)):
            m = masks[i]
            if m.shape != (h, w):  # safety: should not happen with retina_masks
                import cv2
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            out.append({
                "cls": self.names[int(result.boxes.cls[i])],
                "confidence": float(result.boxes.conf[i]),
                "mask": m,
                "box": tuple(float(v) for v in result.boxes.xyxy[i].tolist()),
            })
        return out
