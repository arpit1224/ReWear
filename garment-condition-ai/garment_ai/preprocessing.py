"""
IMAGE PREPROCESSING
===================
Steps applied to every input photo before damage is measured:

1. Consistent input formatting - load as 8-bit BGR colour (OpenCV's channel order),
   fix phone-camera rotation (EXIF), drop any alpha channel.
2. Resizing - scale so the longest side equals `working_long_side` (1280 px).
   All pixel areas are measured at this one resolution, so numbers from
   different photos are comparable.
3. Normalisation - for garment segmentation the image is converted to the
   CIE-Lab colour space and the background colour is estimated from the image
   border, so lighting differences between photos are compensated.
   (The YOLO model applies its own normalisation: pixel values / 255.)
4. Background separation + garment segmentation - OpenCV GrabCut produces a
   binary mask: 1 = garment pixel, 0 = background (table, grid, camera stand).

The garment mask is the denominator of the damage percentage, so its quality
is checked and a warning is raised when it looks unreliable.
"""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# 1 + 2. Loading, formatting and resizing
# --------------------------------------------------------------------------- #
def load_image(path):
    """Load an image file as an 8-bit, 3-channel BGR array with EXIF rotation applied."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    # IMREAD_COLOR applies EXIF orientation and always returns 3 channels.
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not read {path} - is it a valid JPG/PNG?")
    return image


def resize_long_side(image, long_side):
    """Resize so that max(height, width) == long_side, keeping the aspect ratio."""
    h, w = image.shape[:2]
    scale = long_side / max(h, w)
    if abs(scale - 1.0) < 1e-6:
        return image.copy()
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=interp)


# --------------------------------------------------------------------------- #
# 3 + 4. Garment segmentation (background separation)
# --------------------------------------------------------------------------- #
@dataclass
class GarmentSegmentation:
    mask: np.ndarray                      # uint8, 1 = garment, 0 = background (working resolution)
    area_px: int                          # number of garment pixels
    image_fraction: float                 # garment area / image area
    warnings: list = field(default_factory=list)
    method: str = ""

    @property
    def reliable(self):
        return not self.warnings


def _background_score(small_bgr, cfg):
    """
    Per-pixel score of "how different is this pixel from the background table".
    Score >= 1 means clearly garment, score near 0 means looks like table.

    The table is light and colourless (white tiles or light grey), so a pixel is
    garment-like if it is either COLOURFUL compared with the table (Lab a/b
    distance) or DARKER than the table (Lab L drop). Bright glare is not darker,
    so it is not mistaken for garment.
    """
    blurred = cv2.medianBlur(small_bgr, cfg["median_blur"])   # erase thin grid lines
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB).astype(np.float32)

    h, w = lab.shape[:2]
    b = max(3, int(cfg["border_frac"] * min(h, w)))
    border = np.concatenate([
        lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
        lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3),
    ])
    # Median of the border = typical table colour. A garment touching the
    # border only shifts the median if it covers most of the border.
    bg_L, bg_a, bg_b = np.median(border, axis=0)

    chroma = np.hypot(lab[..., 1] - bg_a, lab[..., 2] - bg_b)
    darkness = np.clip(bg_L - lab[..., 0], 0, None)
    score = np.maximum(chroma / cfg["chroma_scale"], darkness / cfg["darkness_scale"])
    return score, (float(bg_L), float(bg_a), float(bg_b))


def _grid_line_cue(small_bgr, cfg):
    """
    Since January 2023 the dataset's table has a 10 x 10 cm grid of dark lines.
    The garment HIDES the grid, so:
        * pixels on visible grid lines  -> certainly table (background)
        * areas with no grid lines      -> probably garment, even a white garment
    Returns (grid_line_mask, grid_density, has_grid).
    """
    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    # Black-hat transform highlights thin dark lines on a light surface.
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    lines = (blackhat > cfg["grid_line_contrast"]).astype(np.uint8)
    # Keep only long straight horizontal/vertical segments (grid), not fabric texture.
    L = cfg["grid_min_line_length"]
    horiz = cv2.morphologyEx(lines, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1)))
    vert = cv2.morphologyEx(lines, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, L)))
    grid = horiz | vert
    k = cfg["grid_density_window"]
    density = cv2.blur(grid.astype(np.float32), (k, k))
    h, w = gray.shape
    b = max(3, int(cfg["border_frac"] * min(h, w)))
    border_density = np.median(np.concatenate([density[:b].ravel(), density[:, :b].ravel(), density[:, -b:].ravel()]))
    return grid, density, bool(border_density > cfg["grid_presence_density"])


def _keep_main_components(mask, min_frac):
    """Remove blobs that are much smaller than the biggest one (camera stand, cables, lint)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.where(areas >= min_frac * areas.max())[0] + 1
    return np.isin(labels, keep).astype(np.uint8)


def _fill_small_holes(mask, max_frac):
    """
    Fill gaps INSIDE the garment that are small relative to the garment.
    A hole in the fabric shows the table through it, so the raw mask has a gap
    there - but the hole is still part of the garment's area, so we fill it.
    Large interior gaps (e.g. between a strap and the body) are left alone.
    """
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return mask
    filled = mask.copy()
    garment_area = mask.sum()
    for i, h in enumerate(hierarchy[0]):
        is_inner = h[3] != -1          # has a parent contour -> it is a gap inside the garment
        if is_inner and cv2.contourArea(contours[i]) <= max_frac * garment_area:
            cv2.drawContours(filled, contours, i, 1, thickness=cv2.FILLED)
    return filled


def segment_garment(image_bgr, cfg):
    """
    Separate the garment from the background using OpenCV GrabCut.

    GrabCut needs a rough first guess of what is foreground/background; we build
    that guess from the background score above, then GrabCut refines the boundary
    using colour models (Gaussian mixtures) and edge information.
    """
    H, W = image_bgr.shape[:2]
    small = resize_long_side(image_bgr, cfg["analysis_long_side"])
    h, w = small.shape[:2]
    score, _ = _background_score(small, cfg)
    grid, density, has_grid = _grid_line_cue(small, cfg)

    # Initial guess for GrabCut
    gc = np.full((h, w), cv2.GC_PR_BGD, np.uint8)        # default: probably background
    gc[score >= 1.0] = cv2.GC_PR_FGD                      # colour says: probably garment
    sure_fg = cv2.erode((score >= 2.0).astype(np.uint8), np.ones((5, 5), np.uint8))
    if has_grid:
        no_grid = (density < cfg["grid_absent_density"]).astype(np.uint8)
        gc[no_grid == 1] = cv2.GC_PR_FGD                  # grid hidden: probably garment
        deep_inside = cv2.erode(no_grid, np.ones((15, 15), np.uint8))
        sure_fg |= deep_inside & (score >= 0.3)
    gc[sure_fg == 1] = cv2.GC_FGD                         # definitely garment
    if has_grid:
        on_regular_grid = cv2.dilate(grid, np.ones((3, 3), np.uint8)).astype(bool) & (density > cfg["grid_absent_density"] * 2)
        gc[on_regular_grid] = cv2.GC_BGD                  # visible grid line: definitely table
    b = max(2, int(0.01 * min(h, w)))
    edge = np.zeros((h, w), bool)
    edge[:b], edge[-b:], edge[:, :b], edge[:, -b:] = True, True, True, True
    gc[edge & (score < 0.5)] = cv2.GC_BGD                 # table at the very border: definitely background

    warnings = []
    if (gc == cv2.GC_FGD).sum() + (gc == cv2.GC_PR_FGD).sum() < 0.01 * h * w:
        warnings.append("Garment hardly differs from the background - segmentation may be wrong.")

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(0)  # GrabCut starts from random k-means: fix the seed so results are reproducible
    try:
        cv2.grabCut(small, gc, None, bgd_model, fgd_model,
                    cfg["grabcut_iterations"], cv2.GC_INIT_WITH_MASK)
        mask = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    except cv2.error:
        # GrabCut fails if one of the classes is empty; fall back to the raw score.
        warnings.append("GrabCut failed - used simple colour threshold instead.")
        mask = (score >= 1.0).astype(np.uint8)

    return _finish_mask(mask, (H, W), cfg, warnings, method="opencv-grabcut")


def _finish_mask(mask, out_hw, cfg, warnings, method):
    """Shared clean-up for any garment mask + quality checks."""
    # Remove thin lines (tape/grid), small blobs, fill fabric holes
    k = cfg["open_kernel"]
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = _keep_main_components(mask, cfg["min_component_frac"])
    mask = _fill_small_holes(mask, cfg["fill_holes_max_frac"])

    # Back to working resolution (smooth upscaling of the mask, then threshold)
    H, W = out_hw
    if mask.shape != (H, W):
        mask = cv2.resize(mask.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        mask = (mask >= 0.5).astype(np.uint8)

    area = int(mask.sum())
    frac = area / float(H * W)
    if frac < cfg["min_garment_frac"]:
        warnings.append(f"Garment covers only {frac:.1%} of the image - segmentation may have missed it.")
    if frac > cfg["max_garment_frac"]:
        warnings.append(f"Garment covers {frac:.1%} of the image - background may be included.")
    return GarmentSegmentation(mask=mask, area_px=area, image_fraction=frac, warnings=warnings, method=method)


class YoloGarmentSegmenter:
    """
    Optional, more robust garment segmentation: a YOLO segmentation model with one
    class 'garment', trained on the garment outlines you annotate (step 3/4 with
    --task garment). Falls back to OpenCV if it finds nothing.
    """

    def __init__(self, weights, config):
        from ultralytics import YOLO
        from .config import pick_device

        self.model = YOLO(str(weights))
        if list(self.model.names.values()) != ["garment"]:
            raise ValueError(f"{weights} is not a garment segmentation model (classes {self.model.names}).")
        self.cfg = config["preprocessing"]["garment_segmentation"]
        self.device = pick_device(config["detection"]["device"])

    def __call__(self, image_bgr):
        H, W = image_bgr.shape[:2]
        r = self.model.predict(image_bgr, imgsz=self.cfg["yolo_imgsz"], conf=self.cfg["yolo_conf"],
                               retina_masks=True, device=self.device, verbose=False)[0]
        if r.masks is None or len(r.masks) == 0:
            seg = segment_garment(image_bgr, self.cfg)
            seg.warnings.append("Garment model found no garment - used OpenCV fallback.")
            return seg
        mask = (r.masks.data.cpu().numpy() > 0.5).any(axis=0).astype(np.uint8)
        return _finish_mask(mask, (H, W), self.cfg, [], method="yolo-garment-model")


def make_garment_segmenter(config, garment_weights=None):
    """
    method 'auto'  : trained YOLO garment model if its weights exist, else OpenCV
    method 'yolo'  : trained YOLO garment model (error if missing)
    method 'opencv': classical OpenCV GrabCut
    """
    from .config import project_path

    cfg = config["preprocessing"]["garment_segmentation"]
    method = cfg.get("method", "auto")
    weights = Path(garment_weights) if garment_weights else project_path(config["paths"]["garment_weights"])
    if method == "yolo" or (method == "auto" and weights.exists()):
        return YoloGarmentSegmenter(weights, config)
    return lambda image_bgr: segment_garment(image_bgr, cfg)


# --------------------------------------------------------------------------- #
# Convenience: everything at once
# --------------------------------------------------------------------------- #
@dataclass
class PreprocessedImage:
    original: np.ndarray       # the photo exactly as loaded
    working: np.ndarray        # resized to the working resolution (what YOLO sees)
    garment: GarmentSegmentation

    def garment_only(self, background_value=255):
        """'Processed garment image': garment kept, background replaced by plain white."""
        out = np.full_like(self.working, background_value)
        m = self.garment.mask.astype(bool)
        out[m] = self.working[m]
        return out


def preprocess(path_or_image, config, garment_segmenter=None):
    """Load -> resize to working resolution -> segment the garment."""
    cfg = config["preprocessing"]
    original = load_image(path_or_image) if isinstance(path_or_image, (str, Path)) else path_or_image
    working = resize_long_side(original, cfg["working_long_side"])
    if garment_segmenter is None:
        garment = segment_garment(working, cfg["garment_segmentation"])
    else:
        garment = garment_segmenter(working)
    return PreprocessedImage(original=original, working=working, garment=garment)
