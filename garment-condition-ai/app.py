import json
import logging
import math
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, abort, redirect, render_template, request, send_from_directory, url_for
from werkzeug.exceptions import RequestEntityTooLarge

from garment_ai.config import PROJECT_ROOT, load_config
from garment_ai.pipeline import GarmentAssessor
from garment_ai.pricing import normalise_tier


MODEL_NOTICE = (
    "Demo only: the current defect weights were smoke-trained on synthetic masks. "
    "They are not validated and must not be used to price real garments."
)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MEDIA_FILENAMES = {
    f"{view}_{suffix}"
    for view in ("front", "back")
    for suffix in (
        "1_original.jpg",
        "2_processed_garment.jpg",
        "3_annotated.jpg",
        "garment_mask.png",
        "defect_mask.png",
    )
} | {"assessment_sheet.jpg"}
logger = logging.getLogger(__name__)


def create_app(test_config=None):
    app = Flask(__name__)
    persistent_root = os.environ.get("RENDER_DISK_PATH")
    if persistent_root:
        runtime_root = Path(persistent_root)
    elif os.environ.get("VERCEL"):
        runtime_root = Path("/tmp")
    else:
        runtime_root = PROJECT_ROOT
    app.config.from_mapping(
        DATABASE=runtime_root / "data" / "web_assessments.sqlite3",
        UPLOADS=runtime_root / "outputs" / "web_uploads",
        RESULTS=runtime_root / "outputs" / "web_assessments",
        MAX_CONTENT_LENGTH=25 * 1024 * 1024,
        ASSESSOR=None,
    )
    if test_config:
        app.config.update(test_config)

    Path(app.config["DATABASE"]).parent.mkdir(parents=True, exist_ok=True)
    Path(app.config["UPLOADS"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["RESULTS"]).mkdir(parents=True, exist_ok=True)
    _initialize_database(app.config["DATABASE"])

    @app.get("/api/health")
    def health():
        from flask import jsonify

        return jsonify({
            "status": "ok",
            "inference_ready": (PROJECT_ROOT / "models" / "defect_seg_best.pt").exists(),
        })

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            notice=MODEL_NOTICE,
            history=_recent_assessments(app.config["DATABASE"]),
            form={},
        )

    @app.post("/assess")
    def assess():
        form = {
            "base_price": request.form.get("base_price", "").strip(),
            "brand_tier": request.form.get("brand_tier", "mid-range").strip(),
        }
        try:
            front = _read_upload(request.files.get("front"), "front")
            back = _read_upload(request.files.get("back"), "back")
            if front is None and back is None:
                raise ValueError("Upload at least one garment photo.")

            try:
                base_price = float(form["base_price"])
            except ValueError as exc:
                raise ValueError("Enter a valid reference price.") from exc
            if not math.isfinite(base_price) or base_price <= 0:
                raise ValueError("Reference price must be greater than zero.")

            config = load_config()
            brand_tier = normalise_tier(
                form["brand_tier"], config["pricing"]["brand_factors"]
            )
            assessment_id = uuid.uuid4().hex
            upload_dir = Path(app.config["UPLOADS"]) / assessment_id
            upload_dir.mkdir(parents=True)
            input_paths = {}
            for view_name, upload in (("front", front), ("back", back)):
                if upload is not None:
                    suffix, content = upload
                    image_path = upload_dir / f"{view_name}{suffix}"
                    image_path.write_bytes(content)
                    input_paths[view_name] = image_path

            assessor = app.config["ASSESSOR"] or _get_assessor()
            report = assessor.assess(
                front=str(input_paths["front"]) if "front" in input_paths else None,
                back=str(input_paths["back"]) if "back" in input_paths else None,
                base_price=base_price,
                brand_tier=brand_tier,
                out_dir=Path(app.config["RESULTS"]) / assessment_id,
            )
            _save_assessment(
                app.config["DATABASE"], assessment_id, report, brand_tier
            )
            return redirect(url_for("show_assessment", assessment_id=assessment_id))
        except ValueError as exc:
            return _render_index(app, error=str(exc), form=form), 400
        except ImportError as exc:
            logger.exception("The trained model runtime is unavailable")
            return _render_index(
                app,
                error=(
                    "Assessment inference is unavailable on this web deployment. "
                    "The YOLO runtime is too large for Vercel's serverless bundle."
                ),
                form=form,
            ), 503
        except FileNotFoundError as exc:
            logger.exception("Model or input file is missing")
            return _render_index(
                app,
                error=f"Cannot run assessment: {exc}",
                form=form,
            ), 503
        except RequestEntityTooLarge:
            raise
        except Exception:
            logger.exception("Garment assessment failed")
            return _render_index(
                app,
                error="Assessment failed. Check the server terminal for details and try again.",
                form=form,
            ), 500

    @app.get("/assessments/<assessment_id>")
    def show_assessment(assessment_id):
        row = _get_assessment(app.config["DATABASE"], assessment_id)
        if row is None:
            abort(404)
        report = json.loads(row["report_json"])
        result = _present_result(assessment_id, report)
        return render_template(
            "index.html",
            notice=MODEL_NOTICE,
            history=_recent_assessments(app.config["DATABASE"]),
            result=result,
            form={"base_price": report["inputs"]["base_price"],
                  "brand_tier": row["brand_tier"]},
        )

    @app.get("/media/<assessment_id>/<filename>")
    def media(assessment_id, filename):
        if not assessment_id.isalnum() or len(assessment_id) != 32:
            abort(404)
        if filename not in MEDIA_FILENAMES:
            abort(404)
        return send_from_directory(
            Path(app.config["RESULTS"]) / assessment_id,
            filename,
        )

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return _render_index(
            app, error="The upload is too large. Keep each photo under 12 MB."
        ), 413

    return app


def _render_index(app, error=None, form=None):
    return render_template(
        "index.html",
        notice=MODEL_NOTICE,
        history=_recent_assessments(app.config["DATABASE"]),
        error=error,
        form=form or {},
    )


@lru_cache(maxsize=1)
def _get_assessor():
    return GarmentAssessor(load_config())


def _read_upload(upload, view_name):
    if upload is None or not upload.filename:
        return None
    suffix = Path(upload.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(f"{view_name.title()} photo must be JPG, PNG, or WEBP.")
    content = upload.stream.read(MAX_IMAGE_BYTES + 1)
    if len(content) > MAX_IMAGE_BYTES:
        raise ValueError(f"{view_name.title()} photo must be 12 MB or smaller.")
    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"{view_name.title()} upload is not a readable image.")
    return suffix, content


def _initialize_database(database):
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS assessments (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                grade TEXT NOT NULL,
                status TEXT NOT NULL,
                damage_pct REAL NOT NULL,
                suggested_price REAL NOT NULL,
                brand_tier TEXT NOT NULL,
                report_json TEXT NOT NULL
            )
            """
        )


def _save_assessment(database, assessment_id, report, brand_tier):
    grade = report["grade"]
    price = report["price"]
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            INSERT INTO assessments
                (id, created_at, grade, status, damage_pct, suggested_price,
                 brand_tier, report_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                assessment_id,
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                grade["grade"],
                grade["status"],
                report["combined"]["damage_pct"],
                price["suggested_price"],
                brand_tier,
                json.dumps(report, ensure_ascii=False),
            ),
        )


def _get_assessment(database, assessment_id):
    if not assessment_id.isalnum() or len(assessment_id) != 32:
        return None
    with sqlite3.connect(database) as connection:
        connection.row_factory = sqlite3.Row
        return connection.execute(
            "SELECT * FROM assessments WHERE id = ?", (assessment_id,)
        ).fetchone()


def _recent_assessments(database, limit=8):
    with sqlite3.connect(database) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT id, created_at, grade, status, damage_pct, suggested_price
            FROM assessments ORDER BY created_at DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def _present_result(assessment_id, report):
    views = []
    for name, view in report["views"].items():
        annotated = f"{name}_3_annotated.jpg"
        views.append({
            "name": name.title(),
            "image_url": url_for(
                "media", assessment_id=assessment_id, filename=annotated
            ),
            "damage_pct": view["damage_pct"],
            "defects": view["defects"],
        })
    return {
        "id": assessment_id,
        "grade": report["grade"],
        "combined": report["combined"],
        "price": report["price"],
        "views": views,
        "sheet_url": url_for(
            "media",
            assessment_id=assessment_id,
            filename="assessment_sheet.jpg",
        ),
    }


app = create_app()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app.run(host="127.0.0.1", port=5000, debug=False)
