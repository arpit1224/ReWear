from contextlib import closing
import io
import shutil
import gc
import tempfile
import unittest
from pathlib import Path
from urllib.parse import urlparse

from app import create_app
from garment_ai.config import PROJECT_ROOT


class FakeAssessor:
    def assess(self, front, back, base_price, brand_tier, out_dir):
        output = Path(out_dir)
        output.mkdir(parents=True)
        (output / "assessment_sheet.jpg").write_bytes(b"sheet")
        shutil.copy(
            PROJECT_ROOT / "sample_images" / "front_2023_12_28_10_34_50.jpg",
            output / "front_3_annotated.jpg",
        )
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
                    "defects": [{
                        "class": "loose_thread",
                        "confidence": 0.8,
                        "low_confidence": False,
                        "description": "Loose thread at the left cuff",
                        "severity": "minor",
                    }],
                    "garment_type": "shirt",
                    "category": "topwear",
                    "colour": "blue",
                    "brand": "unknown",
                    "wear_observations": ["Slight fading at the collar"],
                    "overall_observation": "A well-kept everyday shirt",
                    "image_quality": "good",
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
        self.assertIn(b"AI-powered visual assessment", response.data)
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
        location = urlparse(response.headers["Location"])
        self.assertEqual(location.fragment, "assessment")
        assessment_id = location.path.rsplit("/", 1)[-1]
        self.assertEqual(len(assessment_id), 32)
        media_response = self.client.get(f"/media/{assessment_id}/app.py")
        self.assertEqual(media_response.status_code, 404)

        import sqlite3

        with closing(sqlite3.connect(self.app.config["DATABASE"])) as db:
            row = db.execute(
                "SELECT grade, suggested_price FROM assessments"
            ).fetchone()
        self.assertEqual(row, ("B", 900))

    def test_passport_shows_garment_details_and_collection_keeps_it(self):
        response = self.client.post(
            "/assess",
            data={
                "base_price": "2000",
                "brand_tier": "premium",
                "front": (
                    io.BytesIO(
                        (PROJECT_ROOT / "sample_images" / "front_2023_12_28_10_34_50.jpg").read_bytes()
                    ),
                    "garment.jpg",
                ),
            },
            content_type="multipart/form-data",
        )
        page = self.client.get(response.headers["Location"]).data
        self.assertIn(b"Blue Shirt", page)
        self.assertIn(b"Loose thread at the left cuff", page)
        self.assertIn(b"Slight fading at the collar", page)
        self.assertIn(b"A well-kept everyday shirt", page)
        self.assertIn(b"Saved to your inventory", page)
        self.assertIn(b"is-new", page)

        home = self.client.get("/").data
        self.assertIn(b"Blue Shirt", home)
        self.assertIn(b"data:image/jpeg;base64,", home)
        self.assertNotIn(b"Saved to your inventory", home)


    def _assess(self, brand_tier="mid-range"):
        return self.client.post(
            "/assess",
            data={
                "base_price": "2000",
                "brand_tier": brand_tier,
                "front": (
                    io.BytesIO(
                        (PROJECT_ROOT / "sample_images" / "front_2023_12_28_10_34_50.jpg").read_bytes()
                    ),
                    "garment.jpg",
                ),
            },
            content_type="multipart/form-data",
        )

    def test_photos_survive_when_saved_files_disappear(self):
        # Vercel keeps files only briefly; the photo must still show.
        location = self._assess().headers["Location"]
        assessment_id = location.split("/")[-1].split("?")[0]
        shutil.rmtree(Path(self.app.config["RESULTS"]) / assessment_id)

        page = self.client.get(location).data
        self.assertIn(b'src="data:image/jpeg;base64,', page)
        home = self.client.get("/").data
        self.assertIn(b'src="data:image/jpeg;base64,', home)
        image = self.client.get(f"/media/{assessment_id}/front_3_annotated.jpg")
        self.assertEqual(image.status_code, 200)
        self.assertTrue(image.data.startswith(b"\xff\xd8"))
        sheet = self.client.get(f"/media/{assessment_id}/assessment_sheet.jpg")
        self.assertEqual(sheet.status_code, 404)  # fake sheet is not a real image

        self.client.post(f"/assessments/{assessment_id}/delete")
        gone = self.client.get(f"/media/{assessment_id}/front_3_annotated.jpg")
        self.assertEqual(gone.status_code, 404)

    def test_result_includes_ready_to_paste_listing(self):
        page = self.client.get(self._assess().headers["Location"]).data
        self.assertIn(b"Blue Shirt | Grade B", page)
        self.assertIn(b"Loose thread at the left cuff", page)
        self.assertIn("Price: ₹900.".encode(), page)

    def test_inventory_csv_export(self):
        empty = self.client.get("/inventory.csv")
        self.assertEqual(empty.status_code, 200)
        self.assertEqual(empty.mimetype, "text/csv")
        self.assertIn("attachment", empty.headers["Content-Disposition"])
        self.assertEqual(empty.data.decode().splitlines()[0].split(",")[:3], ["id", "assessed_at", "item"])

        self._assess()
        rows = self.client.get("/inventory.csv").data.decode().splitlines()
        self.assertEqual(len(rows), 2)
        self.assertIn("Blue Shirt", rows[1])
        self.assertIn(",B,", rows[1])

    def test_csv_values_cannot_start_formulas(self):
        from app import _csv_safe

        self.assertEqual(_csv_safe("=HYPERLINK(1)"), "'=HYPERLINK(1)")
        self.assertEqual(_csv_safe("@cmd"), "'@cmd")
        self.assertEqual(_csv_safe("Blue Shirt"), "Blue Shirt")
        self.assertEqual(_csv_safe(900), "900")


    def _assessment_id(self, response):
        return urlparse(response.headers["Location"]).path.rsplit("/", 1)[-1]

    def test_new_piece_needs_seller_check(self):
        page = self.client.get(self._assess().headers["Location"]).data
        self.assertIn(b"Needs your check", page)
        self.assertIn(b"Confirm &amp; mark ready to list", page)
        home = self.client.get("/").data
        self.assertIn(b'data-status="pending"', home)

    def test_seller_can_correct_grade_and_price(self):
        assessment_id = self._assessment_id(self._assess())
        review_url = f"/assessments/{assessment_id}/review"

        # Grade changed, no price given: the formula price for the new grade is used.
        response = self.client.post(review_url, data={"grade": "C", "price": "", "note": "Mark under arm"})
        self.assertEqual(response.status_code, 302)
        page = self.client.get(f"/assessments/{assessment_id}").data
        self.assertIn(b"Checked by you", page)
        self.assertIn("₹500".encode(), page)  # 2000 x 0.25 x 1.00
        self.assertIn(b"AI suggested Grade B", page)
        self.assertIn(b"Blue Shirt | Grade C", page)
        self.assertIn(b"Mark under arm", page)

        # An explicit price wins and flows into the inventory and the CSV.
        self.client.post(review_url, data={"grade": "C", "price": "650"})
        home = self.client.get("/").data
        self.assertIn(b'data-status="ready"', home)
        self.assertIn("₹650".encode(), home)
        row = self.client.get("/inventory.csv").data.decode().splitlines()[1]
        self.assertIn(",B,C,ready to list,", row)
        self.assertIn(",900,650,", row)

        # Reopening the check returns the piece to the AI's values.
        self.client.post(review_url, data={"action": "reopen"})
        page = self.client.get(f"/assessments/{assessment_id}").data
        self.assertIn(b"Needs your check", page)
        self.assertIn(b"Blue Shirt | Grade B", page)

    def test_review_rejects_invalid_input(self):
        assessment_id = self._assessment_id(self._assess())
        url = f"/assessments/{assessment_id}/review"
        self.assertEqual(self.client.post(url, data={"grade": "E"}).status_code, 400)
        self.assertEqual(self.client.post(url, data={"grade": "A", "price": "-5"}).status_code, 400)
        self.assertEqual(self.client.post(url, data={"grade": "A", "price": "abc"}).status_code, 400)
        self.assertEqual(self.client.post("/assessments/" + "0" * 32 + "/review", data={"grade": "A"}).status_code, 404)

    def test_piece_can_be_removed(self):
        assessment_id = self._assessment_id(self._assess())
        results = Path(self.app.config["RESULTS"]) / assessment_id
        self.assertTrue(results.exists())
        response = self.client.post(f"/assessments/{assessment_id}/delete")
        self.assertEqual(response.status_code, 302)
        self.assertFalse(results.exists())
        self.assertEqual(self.client.get(f"/assessments/{assessment_id}").status_code, 404)
        self.assertIn(b"were removed", self.client.get(response.headers["Location"]).data)

    def test_grading_standard_comes_from_config(self):
        page = self.client.get("/").data
        self.assertIn(b"THE GRADING STANDARD", page)
        self.assertIn(b"under 2% of the garment", page)
        self.assertIn(b"0.45", page)


if __name__ == "__main__":
    unittest.main()
