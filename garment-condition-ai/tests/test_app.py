from contextlib import closing
import io
import gc
import tempfile
import unittest
from pathlib import Path

from app import create_app
from garment_ai.config import PROJECT_ROOT


class FakeAssessor:
    def assess(self, front, back, base_price, brand_tier, out_dir):
        output = Path(out_dir)
        output.mkdir(parents=True)
        (output / "assessment_sheet.jpg").write_bytes(b"sheet")
        (output / "front_3_annotated.jpg").write_bytes(b"annotated")
        return {
            "inputs": {"base_price": base_price},
            "grade": {
                "grade": "B",
                "status": "CONFIDENT",
                "grade_reason": "minor damage",
                "review_reasons": [],
            },
            "combined": {"damage_pct": 0.6},
            "price": {
                "brand_tier": brand_tier,
                "suggested_price": base_price * 0.45,
                "calculation": "Reference price x condition factor",
            },
            "views": {
                "front": {
                    "damage_pct": 0.6,
                    "defects": [],
                }
            },
        }


class AssessmentWebsiteTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.app = create_app({
            "TESTING": True,
            "DATABASE": root / "assessments.sqlite3",
            "UPLOADS": root / "uploads",
            "RESULTS": root / "results",
            "ASSESSOR": FakeAssessor(),
        })
        self.client = self.app.test_client()

    def tearDown(self):
        gc.collect()
        self.temp_dir.cleanup()

    def test_health_endpoint_reports_status(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'"status":"ok"', response.data)

    def test_homepage_explains_model_readiness(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"smoke-trained on synthetic masks", response.data)
        self.assertIn(b"Start an assessment", response.data)

    def test_requires_at_least_one_photo(self):
        response = self.client.post(
            "/assess",
            data={"base_price": "2000", "brand_tier": "mid-range"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Upload at least one garment photo", response.data)

    def test_assessment_is_saved_and_result_media_is_served(self):
        response = self.client.post(
            "/assess",
            data={
                "base_price": "2000",
                "brand_tier": "mid-range",
                "front": (
                    io.BytesIO(
                        (PROJECT_ROOT / "sample_images" / "front_2023_12_28_10_34_50.jpg").read_bytes()
                    ),
                    "garment.jpg",
                ),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 302)
        result_response = self.client.get(response.headers["Location"])
        self.assertEqual(result_response.status_code, 200)
        self.assertIn(b"900", result_response.data)
        assessment_id = response.headers["Location"].rsplit("/", 1)[-1]
        media_response = self.client.get(f"/media/{assessment_id}/app.py")
        self.assertEqual(media_response.status_code, 404)

        import sqlite3

        with closing(sqlite3.connect(self.app.config["DATABASE"])) as db:
            row = db.execute(
                "SELECT grade, suggested_price FROM assessments"
            ).fetchone()
        self.assertEqual(row, ("B", 900))


if __name__ == "__main__":
    unittest.main()
