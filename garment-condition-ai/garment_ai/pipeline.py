"""
FINAL INFERENCE PIPELINE
========================
    photo(s) -> preprocessing -> garment mask -> YOLO defects -> damage % -> grade -> price -> report

Usage from Python:
    from garment_ai.config import load_config
    from garment_ai.pipeline import GarmentAssessor
    assessor = GarmentAssessor(load_config())
    report = assessor.assess(front="front.jpg", back="back.jpg", base_price=2000, brand_tier="mid-range")
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .config import project_path
from .damage import combine_views, measure_damage
from .detection import DefectDetector
from .grading import assess_grade
from .preprocessing import make_garment_segmenter, preprocess
from .pricing import price_with_uncertainty
from .visualize import annotated_image, assessment_sheet, processed_garment_image


class GarmentAssessor:
    def __init__(self, config, weights=None, garment_weights=None):
        self.config = config
        self.detector = DefectDetector(weights or project_path(config["paths"]["weights"]), config)
        self.segment_garment = make_garment_segmenter(config, garment_weights)

    # ------------------------------------------------------------------ #
    def analyse_view(self, image, view):
        """Everything for ONE photo: preprocessing, detection and damage measurement."""
        pre = preprocess(image, self.config, self.segment_garment)
        detections = self.detector.detect(pre.working)
        damage = measure_damage(view, pre.garment.mask, detections, self.config["detection"])
        return {"view": view, "pre": pre, "damage": damage, "raw_detection_count": len(detections)}

    # ------------------------------------------------------------------ #
    def assess(self, front=None, back=None, base_price=None, brand_tier="mid-range", out_dir=None, save=True):
        if front is None and back is None:
            raise ValueError("Provide at least one image (front and/or back).")
        cfg = self.config
        views = [self.analyse_view(p, v) for v, p in (("front", front), ("back", back)) if p is not None]
        damages = [v["damage"] for v in views]

        # ---- reasons a human should check this result -------------------------
        review = []
        for v in views:
            for w in v["pre"].garment.warnings:
                review.append(f"{v['view']}: {w}")
            if v["damage"].garment_px == 0:
                review.append(f"{v['view']}: no garment found - damage % cannot be computed.")
        if len(damages) == 2 and min(d.garment_px for d in damages) > 0:
            ratio = max(d.garment_px for d in damages) / min(d.garment_px for d in damages)
            if ratio > cfg["views"]["max_area_ratio"]:
                review.append(
                    f"Front and back garment areas differ by x{ratio:.2f} (> x{cfg['views']['max_area_ratio']}): "
                    "different zoom/folding or a segmentation error - the combined % is less reliable; "
                    "check the per-view percentages.")

        grade = assess_grade(damages, cfg, extra_review_reasons=review)
        combined_pct = combine_views(damages, cfg["views"])
        price = price_with_uncertainty(base_price, grade, brand_tier, cfg) if base_price is not None else None

        report = {
            "inputs": {"front": str(front) if front is not None else None,
                       "back": str(back) if back is not None else None,
                       "base_price": base_price, "brand_tier": brand_tier,
                       "defect_model": str(self.detector.model.ckpt_path),
                       "garment_segmentation": views[0]["pre"].garment.method},
            "views": {d.view: d.summary() for d in damages},
            "combined": {
                "method": cfg["views"]["combine"] if len(damages) > 1 else "single view",
                "garment_area_px": sum(d.garment_px for d in damages),
                "defect_area_px": sum(d.defect_px() for d in damages),
                "damage_pct": round(combined_pct, 4),
                "per_view_damage_pct": {d.view: round(d.damage_pct(), 4) for d in damages},
            },
            "grade": grade,
            "price": price,
            "notes": [
                "Areas are pixel counts at a working resolution of "
                f"{cfg['preprocessing']['working_long_side']} px (long side): an image-based estimate, "
                "not a physical measurement in cm2.",
                "Only holes and stains are detected; other damage (pilling, fading, smell, broken "
                "fastenings) is not assessed.",
                "Grading thresholds and price factors are preliminary and configurable (config.yaml).",
            ],
        }
        report["summary_text"] = format_report(report, cfg)

        if save:
            out_dir = Path(out_dir) if out_dir else project_path(cfg["paths"]["outputs_dir"]) / time.strftime(
                "assessment_%Y%m%d_%H%M%S")
            report["output_files"] = self._save(views, report, out_dir)
        return report

    # ------------------------------------------------------------------ #
    def _save(self, views, report, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        files, sheet_rows = {}, []
        for v in views:
            name, pre, dmg = v["view"], v["pre"], v["damage"]
            processed = processed_garment_image(pre.working, dmg.garment_mask)
            annotated = annotated_image(pre.working, dmg)
            paths = {
                "original": out_dir / f"{name}_1_original.jpg",
                "processed_garment": out_dir / f"{name}_2_processed_garment.jpg",
                "annotated": out_dir / f"{name}_3_annotated.jpg",
                "garment_mask": out_dir / f"{name}_garment_mask.png",
                "defect_mask": out_dir / f"{name}_defect_mask.png",
            }
            cv2.imwrite(str(paths["original"]), pre.original)
            cv2.imwrite(str(paths["processed_garment"]), processed)
            cv2.imwrite(str(paths["annotated"]), annotated)
            cv2.imwrite(str(paths["garment_mask"]), dmg.garment_mask * 255)
            cv2.imwrite(str(paths["defect_mask"]), dmg.union_mask().astype(np.uint8) * 255)
            files[name] = {k: str(p) for k, p in paths.items()}
            sheet_rows.append((name, pre.working, processed, annotated))

        lines = report["summary_text"].replace("₹", self.config["pricing"]["currency_text"]).splitlines()
        sheet = assessment_sheet(sheet_rows, [l for l in lines if not l.startswith("=")],
                                 status_ok=report["grade"]["status"] == "CONFIDENT")
        files["assessment_sheet"] = str(out_dir / "assessment_sheet.jpg")
        cv2.imwrite(files["assessment_sheet"], sheet)
        (out_dir / "report.txt").write_text(report["summary_text"], encoding="utf-8")
        files["report_txt"] = str(out_dir / "report.txt")
        files["report_json"] = str(out_dir / "report.json")
        report_copy = dict(report, output_files=files)
        (out_dir / "report.json").write_text(json.dumps(report_copy, indent=2, ensure_ascii=False), encoding="utf-8")
        return files


def format_report(r, cfg):
    """Human-readable report (printed in the terminal and saved as report.txt)."""
    g, c = r["grade"], r["combined"]
    L = ["=" * 72, "GARMENT CONDITION ASSESSMENT", "=" * 72]
    for view, v in r["views"].items():
        L.append(f"[{view.upper()}] garment area: {v['garment_area_px']:,} px | defect area: "
                 f"{v['total_defect_area_px']:,} px | damage: {v['damage_pct']:.2f}%")
        if not v["defects"]:
            L.append("    no holes or stains detected")
        for d in v["defects"]:
            flag = "  LOW CONFIDENCE" if d["low_confidence"] else ""
            L.append(f"    #{d['id']} {d['class']:<5} confidence {d['confidence']:.2f} | {d['location']:<14} | "
                     f"{d['area_px']:,} px ({d['area_pct_of_garment']:.3f}% of garment){flag}")
        if v["overlap_counted_once_px"] > 0:
            L.append(f"    ({v['overlap_counted_once_px']:,} px where masks overlap were counted once)")
    if len(r["views"]) > 1:
        per = " | ".join(f"{k} {p:.2f}%" for k, p in c["per_view_damage_pct"].items())
        L.append(f"COMBINED ({c['method']}): {c['defect_area_px']:,} / {c['garment_area_px']:,} px "
                 f"= {c['damage_pct']:.2f}%   [{per}]")
    else:
        L.append(f"DAMAGE: {c['defect_area_px']:,} / {c['garment_area_px']:,} px = {c['damage_pct']:.2f}%")
    L.append(f"GRADE: {g['grade']}  ({g['grade_reason']})  - status: {g['status']}")
    if len(g["possible_grades"]) > 1:
        L.append(f"Possible grades: {', '.join(g['possible_grades'])}")
    low = g["low_confidence_detections"]
    if low:
        more = f"; ... and {len(low) - 8} more" if len(low) > 8 else ""
        L.append(f"LOW CONFIDENCE detections ({len(low)}): " + "; ".join(low[:8]) + more)
    if g["review_reasons"]:
        L.append("REVIEW REQUIRED because:")
        L += [f"  - {x}" for x in g["review_reasons"]]
    p = r["price"]
    if p:
        L.append(f"PRICE: {p['calculation']}")
        if p["price_range_if_uncertain"]:
            L.append(f"Price range across possible grades: {p['price_range_if_uncertain']['text']}")
    else:
        L.append("PRICE: not calculated (no base price given)")
    L.append("Note: pixel-based estimate, not cm2. Detects holes and stains only. Thresholds/factors are preliminary.")
    L.append("=" * 72)
    return "\n".join(L)
