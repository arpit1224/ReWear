"""
VISUAL OUTPUT
=============
Builds the images saved for every assessment:
  * processed garment image  - background removed (white), garment outline in green
  * annotated image          - each defect mask filled + outlined, labelled "#id class conf"
  * assessment sheet         - original | processed | annotated for each view + text summary
"""
import textwrap

import cv2
import numpy as np

COLOURS = {"hole": (40, 40, 230), "stain": (0, 170, 255)}   # BGR: red, orange
GARMENT = (60, 190, 60)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def processed_garment_image(working, garment_mask):
    out = np.full_like(working, 255)
    m = garment_mask.astype(bool)
    out[m] = working[m]
    contours, _ = cv2.findContours(garment_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, GARMENT, 2)
    return out


def annotated_image(working, view_damage):
    out = working.copy()
    contours, _ = cv2.findContours(view_damage.garment_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, GARMENT, 2)
    overlay = out.copy()
    for d in view_damage.defects:
        overlay[d.mask] = COLOURS.get(d.cls, (255, 0, 255))
    out = cv2.addWeighted(overlay, 0.55, out, 0.45, 0)
    for d in view_damage.defects:
        colour = COLOURS.get(d.cls, (255, 0, 255))
        cnts, _ = cv2.findContours(d.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, colour, 2)
        x1, y1, x2, y2 = (int(v) for v in d.box)
        # small defects are hard to see -> also draw a box around them
        cv2.rectangle(out, (x1 - 6, y1 - 6), (x2 + 6, y2 + 6), colour, 1)
        label = f"#{d.id} {d.cls} {d.confidence:.2f}" + (" LOW CONF" if d.low_confidence else "")
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.55, 1)
        ty = max(th + 4, y1 - 10)
        cv2.rectangle(out, (x1 - 6, ty - th - 4), (x1 - 6 + tw + 6, ty + 4), colour, -1)
        cv2.putText(out, label, (x1 - 3, ty), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _fit(img, width):
    h, w = img.shape[:2]
    return cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)


def _titled(img, title, width):
    img = _fit(img, width)
    bar = np.full((30, width, 3), 40, np.uint8)
    cv2.putText(bar, title, (8, 21), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def assessment_sheet(view_images, summary_lines, status_ok, tile_width=600):
    """view_images: list of (view_name, original, processed, annotated)."""
    rows = []
    for name, original, processed, annotated in view_images:
        rows.append(np.hstack([
            _titled(original, f"{name.upper()} - 1. original", tile_width),
            _titled(processed, f"{name.upper()} - 2. processed garment", tile_width),
            _titled(annotated, f"{name.upper()} - 3. defects detected", tile_width),
        ]))
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows]

    wrapped = []
    for line in summary_lines:
        wrapped += textwrap.wrap(line, width=int(width / 10.5)) or [""]
    panel = np.full((24 * len(wrapped) + 30, width, 3), 250, np.uint8)
    for i, line in enumerate(wrapped):
        colour = (20, 20, 20)
        if line.startswith("GRADE"):
            colour = (30, 140, 30) if status_ok else (0, 90, 230)
        elif line.startswith("REVIEW") or line.startswith("  - ") or "LOW CONF" in line:
            colour = (0, 90, 230)
        cv2.putText(panel, line, (14, 30 + 24 * i), FONT, 0.6, colour, 1 if not line.startswith("GRADE") else 2,
                    cv2.LINE_AA)
    return np.vstack(rows + [panel])
