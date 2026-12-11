
import cv2
import numpy as np
from pathlib import Path

from garment_ai.damage import Defect, ViewDamage, combine_views
from garment_ai.gemini_assessor import GeminiGarmentInspector
from garment_ai.grading import assess_grade
from garment_ai.pricing import price_with_uncertainty


class GeminiGarmentAssessor:
    """
    Gemini-based garment assessment.

    Gemini supplies visual estimates, not pixel measurements.
    Synthetic masks are used only to adapt those estimates to the
    existing grading system. They are NOT real segmentation masks.
    """

    def __init__(self, config):
        self.config = config
        self.inspector = GeminiGarmentInspector()

    def _make_view_damage(self, view_name, inspection):
        # A 100 x 100 bookkeeping grid gives 0.01% resolution.
        # It does not represent actual garment pixels.
        shape = (100, 100)
        garment_mask = np.ones(shape, dtype=np.uint8)
        garment_px = 10000

        defects = []
        used_pixels = 0

        for index, item in enumerate(inspection.get("defects", []), start=1):
            defect_type = str(item.get("type", "other")).lower()

            try:
                area = float(item.get("estimated_area_percent", 0))
                confidence = float(item.get("confidence", 0.5))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Gemini returned an invalid defect estimate."
                ) from exc

            if not np.isfinite(area) or not np.isfinite(confidence):
                raise ValueError("Gemini returned an invalid numeric estimate.")

            area = min(100.0, max(0.0, area))
            confidence = min(1.0, max(0.0, confidence))

            # Keep masks disjoint so the existing union-area calculation
            # does not count two reported defects as the same pixels.
            requested_pixels = round(area * 100)
            available_pixels = garment_px - used_pixels
            pixel_count = min(requested_pixels, available_pixels)

            mask = np.zeros(shape, dtype=bool)

            if pixel_count > 0:
                flat_mask = mask.reshape(-1)
                flat_mask[used_pixels:used_pixels + pixel_count] = True
                used_pixels += pixel_count

            measured_area = pixel_count / 100.0

            defects.append(
                Defect(
                    id=index,
                    cls=defect_type,
                    confidence=confidence,
                    mask=mask,
                    box=(0, 0, 0, 0),
                    area_px=pixel_count,
                    area_pct=measured_area,
                    centroid=(0, 0),
                    location="not available from visual estimate",
                    low_confidence=(
                        confidence
                        < self.config["detection"]["conf_confident"]
                    ),
                )
            )

        return ViewDamage(
            view=view_name,
            garment_mask=garment_mask,
            garment_px=garment_px,
            defects=defects,
        )

    def assess(
        self,
        front=None,
        back=None,
        base_price=None,
        brand_tier="mid-range",
        out_dir=None,
        save=True,
    ):
        if not front and not back:
            raise ValueError("Upload at least one garment photo.")

        if base_price is None or float(base_price) <= 0:
            raise ValueError("Reference price must be greater than zero.")

        out_dir = Path(out_dir or "outputs/gemini_assessments")
        out_dir.mkdir(parents=True, exist_ok=True)

        views = {}
        damage_views = []
        review_reasons = [
            "Gemini damage percentages are visual estimates, not pixel measurements.",
            "Human verification is required before relying on the grade or price.",
        ]

        for name, image_path in (("front", front), ("back", back)):
            if not image_path:
                continue

            inspection = self.inspector.inspect(str(image_path))

            view_damage = self._make_view_damage(name, inspection)
            damage_views.append(view_damage)

            defects = [
                {
                    "class": defect.cls,
                    "confidence": defect.confidence,
                    "low_confidence": defect.low_confidence,
                    "description": str(
                        source.get("description", "")
                    ),
                    "severity": str(source.get("severity", "minor")),
                    "estimated_area_percent": defect.area_pct,
                }
                for defect, source in zip(
                    view_damage.defects,
                    inspection.get("defects", []),
                )
            ]

            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not read the {name} image.")

            # Preserve the uploaded photo for the existing results page.
            cv2.imwrite(
                str(out_dir / f"{name}_3_annotated.jpg"),
                image,
            )

            views[name] = {
                "damage_pct": round(view_damage.damage_pct(), 2),
                "defects": defects,
                "garment_type": inspection.get("garment_type", "Unknown"),
                "category": inspection.get("category", "Unknown"),
                "colour": inspection.get("colour", "Unknown"),
                "brand": inspection.get("brand", "unknown"),
                "visible_condition": inspection.get(
                    "visible_condition", "Unknown"
                ),
                "wear_observations": inspection.get(
                    "wear_observations", []
                ),
                "overall_observation": inspection.get(
                    "overall_observation", ""
                ),
                "image_quality": inspection.get("image_quality", "unknown"),
            }

            if inspection.get("needs_human_review", True):
                review_reasons.append(
                    f"{name.title()} photo was flagged by Gemini for review."
                )

            if inspection.get("image_quality") != "good":
                review_reasons.append(
                    f"{name.title()} photo quality may affect the assessment."
                )

        grading_result = assess_grade(
            damage_views,
            self.config,
            extra_review_reasons=review_reasons,
        )

        combined_damage = combine_views(
            damage_views,
            self.config["views"],
        )

        combined = {
            "damage_pct": round(combined_damage, 2),
            "grade": grading_result["grade"],
        }

        price = price_with_uncertainty(
            float(base_price),
            grading_result,
            brand_tier,
            self.config,
        )

        report = {
            "inputs": {
                "base_price": float(base_price),
                "brand_tier": brand_tier,
            },
            "views": views,
            "combined": combined,
            "grade": grading_result,
            "price": price,
            "notes": [
                "Assessment generated using Gemini image analysis.",
                "Damage percentages are rough visual estimates, not pixel measurements.",
                "Front and back estimates are combined using the configured view-combination rule.",
                "Suggested prices use preliminary pricing factors.",
                "Human verification is required before making resale decisions.",
            ],
        }

        # Create a basic assessment sheet for the existing results page.
        sheet = np.full((420, 1100, 3), 255, dtype=np.uint8)

        lines = [
            "GARMENT CONDITION ASSESSMENT",
            f"AI assessment: Grade {grading_result['grade']}",
            f"Review status: {grading_result['status']}",
            f"Estimated damage: {combined['damage_pct']:.2f}%",
            f"Suggested price: Rs. {price['suggested_price']:.2f}",
            "Note: Damage percentages are visual estimates, not pixel measurements.",
            "Human verification is required.",
        ]

        for index, line in enumerate(lines):
            cv2.putText(
                sheet,
                line,
                (35, 55 + index * 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75 if index else 0.95,
                (30, 30, 30),
                2,
                cv2.LINE_AA,
            )

        cv2.imwrite(str(out_dir / "assessment_sheet.jpg"), sheet)

        return report
