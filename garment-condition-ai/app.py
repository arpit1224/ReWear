import csv
import io
import json
import logging
import math
import os
import base64
import shutil
import sqlite3
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from flask import (
    Flask, Response, abort, current_app, redirect, render_template, request,
    send_from_directory, url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge

from dotenv import load_dotenv

ENV_FILE = Path(__file__).resolve().with_name(".env")
load_dotenv(ENV_FILE)

from garment_ai.config import PROJECT_ROOT, load_config
from garment_ai.gemini_pipeline import GeminiGarmentAssessor
from garment_ai.pricing import normalise_tier, suggest_price


MODEL_NOTICE = (
    "AI-powered visual assessment using Gemini. Damage percentages are "
    "approximate visual estimates, not pixel measurements. All grades and "
    "prices require human verification. Pricing factors are preliminary."
)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_IMAGE_BYTES = 12 * 1024 * 1024
GRADES = "ABCD"
MAX_NOTE_CHARS = 500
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
            "inference_ready": _has_api_key(),
            "key_check": _key_fingerprint(),
            "model": os.environ.get("GEMINI_MODEL") or "default",
        })

    @app.get("/")
    def index():
        return _render_index(app)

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
            _store_media(
                app.config["DATABASE"], assessment_id,
                Path(app.config["RESULTS"]) / assessment_id,
            )
            return redirect(
                url_for(
                    "show_assessment",
                    assessment_id=assessment_id,
                    saved=1,
                    _anchor="assessment",
                )
            )
        except ValueError as exc:
            return _render_index(app, error=str(exc), form=form), 400
        except ImportError as exc:
            logger.exception("Gemini assessment runtime is unavailable")
            return _render_index(
                app,
                error=(
                    "Gemini assessment is unavailable. Check that the Gemini SDK "
                    "is installed and the application environment is configured correctly."
                ),
                form=form,
            ), 503
        except FileNotFoundError as exc:
            logger.exception("Gemini model or input file is missing")
            return _render_index(
                app,
                error=f"Cannot run assessment: {exc}",
                form=form,
            ), 503
        except RequestEntityTooLarge:
            raise
        except Exception as exc:
            logger.exception("Garment assessment failed")
            return _render_index(app, error=_explain_failure(exc), form=form), 500

    @app.get("/assessments/<assessment_id>")
    def show_assessment(assessment_id):
        row = _get_assessment(app.config["DATABASE"], assessment_id)
        if row is None:
            abort(404)
        report = json.loads(row["report_json"])
        result = _present_result(assessment_id, report, row)
        return _render_index(
            app,
            result=result,
            just_saved=request.args.get("saved") == "1",
            just_reviewed=request.args.get("reviewed") == "1",
            form={"base_price": f'{report["inputs"]["base_price"]:g}',
                  "brand_tier": row["brand_tier"]},
        )

    @app.post("/assessments/<assessment_id>/review")
    def review_assessment(assessment_id):
        database = app.config["DATABASE"]
        row = _get_assessment(database, assessment_id)
        if row is None:
            abort(404)
        if request.form.get("action") == "reopen":
            _store_review(database, assessment_id, None, None, None)
            return redirect(url_for("show_assessment", assessment_id=assessment_id,
                                    _anchor="passport"))

        report = json.loads(row["report_json"])
        grade = request.form.get("grade", "").strip().upper()
        if grade not in GRADES:
            abort(400, "Choose a grade from A to D.")
        price_text = request.form.get("price", "").replace(",", "").strip()
        if price_text:
            try:
                final_price = float(price_text)
            except ValueError:
                abort(400, "Enter a valid price.")
            if not math.isfinite(final_price) or final_price <= 0:
                abort(400, "The price must be greater than zero.")
        else:
            final_price = suggest_price(
                report["inputs"]["base_price"], grade, row["brand_tier"], load_config()
            )["suggested_price"]
        note = request.form.get("note", "").strip()[:MAX_NOTE_CHARS] or None
        _store_review(database, assessment_id, grade, round(final_price, 2), note)
        return redirect(url_for("show_assessment", assessment_id=assessment_id,
                                reviewed=1, _anchor="passport"))

    @app.post("/assessments/<assessment_id>/delete")
    def delete_assessment(assessment_id):
        database = app.config["DATABASE"]
        if _get_assessment(database, assessment_id) is None:
            abort(404)
        with closing_db(database) as connection:
            connection.execute("DELETE FROM assessments WHERE id = ?", (assessment_id,))
            connection.execute("DELETE FROM media WHERE assessment_id = ?", (assessment_id,))
        for folder in (app.config["RESULTS"], app.config["UPLOADS"]):
            shutil.rmtree(Path(folder) / assessment_id, ignore_errors=True)
        return redirect(url_for("index", removed=1, _anchor="inventory"))

    @app.get("/media/<assessment_id>/<filename>")
    def media(assessment_id, filename):
        if not assessment_id.isalnum() or len(assessment_id) != 32:
            abort(404)
        if filename not in MEDIA_FILENAMES:
            abort(404)
        if not (Path(app.config["RESULTS"]) / assessment_id / filename).is_file():
            # Serverless hosts keep files only briefly; fall back to the copy
            # saved with the assessment.
            data = _media_bytes(app.config["DATABASE"], assessment_id, filename)
            if data is None:
                abort(404)
            return Response(data, mimetype="image/jpeg",
                            headers={"Cache-Control": "private, max-age=86400"})
        return send_from_directory(
            Path(app.config["RESULTS"]) / assessment_id,
            filename,
        )

    @app.get("/inventory.csv")
    def inventory_csv():
        return Response(
            _inventory_csv(app.config["DATABASE"]),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=rewear-inventory.csv"},
        )

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return _render_index(
            app, error="The upload is too large. Keep each photo under 12 MB."
        ), 413

    return app


def _render_index(app, error=None, form=None, **context):
    config = load_config()
    return render_template(
        "index.html",
        notice=MODEL_NOTICE,
        history=_recent_assessments(app.config["DATABASE"]),
        inventory=_inventory_summary(app.config["DATABASE"]),
        pricing=_pricing_public(config),
        grading=_grading_standard(config),
        inference_ready=bool(app.config["ASSESSOR"]) or _has_api_key(),
        removed=request.args.get("removed") == "1",
        error=error,
        form=form or {},
        **context,
    )


class closing_db:
    """sqlite3's own context manager commits but never closes the connection."""

    def __init__(self, database):
        self.connection = sqlite3.connect(database)
        self.connection.row_factory = sqlite3.Row

    def __enter__(self):
        return self.connection

    def __exit__(self, exc_type, *_):
        try:
            if exc_type is None:
                self.connection.commit()
        finally:
            self.connection.close()


@lru_cache(maxsize=1)
def _explain_failure(exc):
    """Turn an inspection failure into a message the seller can act on."""
    code = getattr(exc, "code", None)
    text = str(exc)
    lowered = text.lower()
    if type(exc).__name__ == "LocalProtocolError":
        reason = ("The GEMINI_API_KEY saved on this server contains characters that "
                  "cannot be sent (often a line break or a pasted 'GEMINI_API_KEY='). "
                  "Re-enter only the key itself in the hosting settings, then redeploy.")
    elif "api key" in lowered or "api_key" in lowered or code in (401, 403):
        reason = ("Gemini rejected the API key. Check that GEMINI_API_KEY on this "
                  "server is copied exactly, with no quotes or spaces, then redeploy.")
    elif code == 404 or "not found" in lowered:
        reason = (f"The Gemini model '{os.environ.get('GEMINI_MODEL', 'default')}' was "
                  "not found. Check GEMINI_MODEL on this server, or remove it.")
    elif code == 429 or "quota" in lowered or "resource_exhausted" in lowered:
        reason = "The Gemini free quota is used up for now. Wait a minute and try again."
    elif code in (500, 502, 503, 504) or "overloaded" in lowered or "unavailable" in lowered:
        reason = "Gemini is busy right now. Try again in a minute."
    elif "timed out" in lowered or "timeout" in lowered or "Timeout" in type(exc).__name__:
        reason = "Gemini took too long to answer. Try again, or use a smaller photo."
    elif type(exc).__module__.startswith(("httpx", "httpcore")):
        reason = ("This server could not reach Gemini (network problem). "
                  "Wait a moment and try again.")
    elif isinstance(exc, RuntimeError) and text:
        reason = text
    else:
        reason = "Something unexpected went wrong. Try again."
    detail = f"{type(exc).__name__}{f' {code}' if code else ''}"
    google_says = getattr(exc, "message", None)
    if google_says:
        detail += f": {str(google_says)[:160]}"
    return f"Assessment failed: {reason} ({detail})"


def _key_fingerprint():
    """A short, one-way code for comparing keys without revealing them."""
    import hashlib

    from garment_ai.gemini_assessor import clean_api_key

    key = clean_api_key(os.environ.get("GEMINI_API_KEY"))
    if not key:
        return None
    digest = hashlib.sha256(key.encode()).hexdigest()[:8]
    return {"length": len(key), "fingerprint": digest}


def _has_api_key():
    """Re-read .env so a key added while the server runs is picked up."""
    if not os.environ.get("GEMINI_API_KEY"):
        load_dotenv(ENV_FILE)
    return bool(os.environ.get("GEMINI_API_KEY"))


def _get_assessor():
    _has_api_key()
    return GeminiGarmentAssessor(load_config())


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


REVIEW_COLUMNS = {
    "reviewed_grade": "TEXT",
    "final_price": "REAL",
    "review_note": "TEXT",
    "reviewed_at": "TEXT",
}
# The seller's check wins over the AI's suggestion wherever a final value is shown.
FINAL_GRADE = "COALESCE(reviewed_grade, grade)"
FINAL_PRICE = "COALESCE(final_price, suggested_price)"


def _initialize_database(database):
    with closing_db(database) as connection:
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
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS media (
                assessment_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                data BLOB NOT NULL,
                PRIMARY KEY (assessment_id, filename)
            )
            """
        )
        existing = {row[1] for row in connection.execute("PRAGMA table_info(assessments)")}
        for column, kind in REVIEW_COLUMNS.items():
            if column not in existing:
                connection.execute(f"ALTER TABLE assessments ADD COLUMN {column} {kind}")


def _store_review(database, assessment_id, grade, final_price, note):
    reviewed_at = (
        datetime.now(timezone.utc).isoformat(timespec="seconds") if grade else None
    )
    with closing_db(database) as connection:
        connection.execute(
            """
            UPDATE assessments
            SET reviewed_grade = ?, final_price = ?, review_note = ?, reviewed_at = ?
            WHERE id = ?
            """,
            (grade, final_price, note, reviewed_at, assessment_id),
        )


def _save_assessment(database, assessment_id, report, brand_tier):
    grade = report["grade"]
    price = report["price"]
    with closing_db(database) as connection:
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


STORED_MEDIA = {
    # filename to save: (source file, longest side in pixels)
    **{f"{v}_3_annotated.jpg": (f"{v}_3_annotated.jpg", 1400) for v in ("front", "back")},
    **{f"{v}_thumb.jpg": (f"{v}_3_annotated.jpg", 360) for v in ("front", "back")},
    "assessment_sheet.jpg": ("assessment_sheet.jpg", 2000),
}


def _store_media(database, assessment_id, results_dir):
    """Keep compressed copies of the result images with the assessment, so
    they survive on hosts (like Vercel) where saved files vanish."""
    rows = []
    for name, (source, longest) in STORED_MEDIA.items():
        path = Path(results_dir) / source
        if not path.is_file():
            continue
        image = cv2.imread(str(path))
        if image is None:
            continue
        height, width = image.shape[:2]
        scale = longest / max(height, width)
        if scale < 1:
            image = cv2.resize(image, (round(width * scale), round(height * scale)),
                               interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 84])
        if ok:
            rows.append((assessment_id, name, encoded.tobytes()))
    if rows:
        with closing_db(database) as connection:
            connection.executemany(
                "INSERT OR REPLACE INTO media (assessment_id, filename, data) VALUES (?, ?, ?)",
                rows,
            )


def _media_bytes(database, assessment_id, filename):
    with closing_db(database) as connection:
        row = connection.execute(
            "SELECT data FROM media WHERE assessment_id = ? AND filename = ?",
            (assessment_id, filename),
        ).fetchone()
    return bytes(row["data"]) if row else None


def _media_src(database, assessment_id, filename, fallback):
    """Inline the image into the page when a stored copy exists."""
    data = _media_bytes(database, assessment_id, filename)
    if data is None:
        return url_for("media", assessment_id=assessment_id, filename=fallback)
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def _get_assessment(database, assessment_id):
    if not assessment_id.isalnum() or len(assessment_id) != 32:
        return None
    with closing_db(database) as connection:
        return connection.execute(
            "SELECT * FROM assessments WHERE id = ?", (assessment_id,)
        ).fetchone()


def _recent_assessments(database, limit=24):
    with closing_db(database) as connection:
        rows = connection.execute(
            f"""
            SELECT id, created_at, {FINAL_GRADE} AS grade, status, damage_pct,
                   {FINAL_PRICE} AS suggested_price, brand_tier,
                   reviewed_at IS NOT NULL AS reviewed, report_json
            FROM assessments ORDER BY created_at DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()
    items = []
    for row in rows:
        item = dict(row)
        try:
            report = json.loads(item.pop("report_json"))
        except (TypeError, ValueError):
            report = {}
        views = report.get("views") or {}
        profile = _garment_profile(views)
        item["title"] = profile["title"]
        item["day"] = _day(item["created_at"]) or item["created_at"][:10]
        item["category"] = profile["category"]
        first = next(iter(views), None)
        item["thumb_url"] = (
            _media_src(database, item["id"], f"{first}_thumb.jpg",
                       fallback=f"{first}_3_annotated.jpg")
            if first else None
        )
        items.append(item)
    return items


_UNKNOWN_VALUES = {"", "unknown", "n/a", "na", "none", "null", "not visible"}


def _garment_profile(views):
    """Summarise the garment details Gemini reported across the uploaded views."""
    view_list = list(views.values())

    def pick(key):
        for view in view_list:
            value = str(view.get(key) or "").strip()
            if value.lower() not in _UNKNOWN_VALUES:
                return value
        return None

    wear = []
    for view in view_list:
        for note in view.get("wear_observations") or []:
            note = str(note).strip()
            if note and note not in wear:
                wear.append(note)

    defects = []
    for name, view in views.items():
        for defect in view.get("defects") or []:
            defects.append({
                "view": name.title(),
                "type": str(defect.get("class", "other")).replace("_", " "),
                "description": defect.get("description") or "",
                "severity": str(defect.get("severity") or "minor").lower(),
                "confidence": defect.get("confidence"),
                "low_confidence": defect.get("low_confidence", False),
            })

    garment_type = pick("garment_type")
    colour = pick("colour")
    title = " ".join(part for part in (colour, garment_type) if part)
    return {
        "title": title.title() if title else "Your piece",
        "garment_type": garment_type,
        "category": pick("category"),
        "colour": colour,
        "brand": pick("brand"),
        "visible_condition": pick("visible_condition"),
        "observation": pick("overall_observation"),
        "image_quality": {
            name.title(): view.get("image_quality")
            for name, view in views.items() if view.get("image_quality")
        },
        "wear": wear,
        "defects": defects,
    }


def _pricing_public(config=None):
    """The pricing factors the page shows and uses for its live estimate."""
    config = config or load_config()
    pricing = config["pricing"]
    return {
        "currency": pricing["currency_symbol"],
        "condition_factors": pricing["condition_factors"],
        "brand_factors": pricing["brand_factors"],
    }


def _grading_standard(config=None):
    """The A-D rules from config.yaml, written for sellers."""
    config = config or load_config()
    g = config["grading"]
    factors = config["pricing"]["condition_factors"]
    rules = {
        "A": ("Like new", f"No visible defects, or one tiny stain up to {g['a_max_spot_pct']:g}% of the garment."),
        "B": ("Light wear", f"Minor visible damage, under {g['b_max_pct']:g}% of the garment in total."),
        "C": ("Visible wear", f"Moderate damage, between {g['b_max_pct']:g}% and {g['c_max_pct']:g}% of the garment."),
        "D": ("Heavy wear", f"Over {g['c_max_pct']:g}% damaged, {g['d_min_hole_count']} or more holes, or one hole of {g['d_single_hole_pct']:g}% or more."),
    }
    return [
        {"grade": grade, "label": label, "rule": rule, "factor": factors[grade]}
        for grade, (label, rule) in rules.items()
    ]


def _inventory_summary(database):
    with closing_db(database) as connection:
        rows = connection.execute(
            f"""
            SELECT {FINAL_GRADE} AS grade, {FINAL_PRICE} AS price, damage_pct,
                   reviewed_at IS NOT NULL AS reviewed
            FROM assessments
            """
        ).fetchall()
    grades = {grade: 0 for grade in GRADES}
    for row in rows:
        grades[row["grade"]] = grades.get(row["grade"], 0) + 1
    ready = [row for row in rows if row["reviewed"]]
    return {
        "count": len(rows),
        "ready": len(ready),
        "pending": len(rows) - len(ready),
        "total_value": sum(row["price"] for row in rows),
        "ready_value": sum(row["price"] for row in ready),
        "avg_damage": (sum(row["damage_pct"] for row in rows) / len(rows)) if rows else 0.0,
        "grades": grades,
    }


def _csv_safe(value):
    """Stop spreadsheet apps from treating AI-written text as a formula."""
    text = "" if value is None else str(value)
    return f"'{text}" if text[:1] in ("=", "+", "-", "@") else text


def _inventory_csv(database):
    with closing_db(database) as connection:
        rows = connection.execute(
            "SELECT * FROM assessments ORDER BY created_at DESC"
        ).fetchall()
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([
        "id", "assessed_at", "item", "category", "colour", "brand", "ai_grade",
        "final_grade", "status", "visible_damage_pct", "original_price",
        "brand_tier", "ai_suggested_price", "final_price", "seller_note",
    ])
    for row in rows:
        try:
            report = json.loads(row["report_json"])
        except (TypeError, ValueError):
            report = {}
        profile = _garment_profile(report.get("views") or {})
        reviewed = row["reviewed_at"] is not None
        writer.writerow([_csv_safe(value) for value in (
            row["id"], row["created_at"], profile["title"], profile["category"],
            profile["colour"], profile["brand"], row["grade"],
            row["reviewed_grade"] or row["grade"],
            "ready to list" if reviewed else "needs check",
            f'{row["damage_pct"]:.2f}', (report.get("inputs") or {}).get("base_price", ""),
            row["brand_tier"], f'{row["suggested_price"]:.0f}',
            f'{(row["final_price"] or row["suggested_price"]):.0f}', row["review_note"] or "",
        )])
    return buffer.getvalue()


def _sentence(text):
    text = str(text).strip()
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else f"{text}."


def _listing_copy(profile, grade, final_price):
    """Draft marketplace copy from the assessment, for the seller to edit."""
    name = " ".join(
        part for part in (profile["brand"], profile["colour"], profile["garment_type"]) if part
    ).strip()
    title = f"{name.title() if name else 'Pre-loved garment'} | Grade {grade}"
    lines = []
    if profile["observation"]:
        lines.append(_sentence(profile["observation"]))
    condition = f"Condition: Grade {grade}"
    if profile["visible_condition"]:
        condition += f" ({profile['visible_condition'].lower()})"
    lines.append(condition + ".")
    if profile["defects"]:
        notes = []
        for defect in profile["defects"]:
            note = f"{defect['severity']} {defect['type']} ({defect['view'].lower()})"
            if defect["description"]:
                note += f": {defect['description'].rstrip('.')}"
            notes.append(note)
        lines.append("Visible details, disclosed: " + "; ".join(notes) + ".")
    else:
        lines.append("No visible defects were found in the photos.")
    if profile["wear"]:
        lines.append("Wear: " + ", ".join(w.rstrip(".").lower() for w in profile["wear"]) + ".")
    if profile["category"]:
        lines.append(f"Category: {profile['category'].lower()}.")
    lines.append(f"Price: \u20b9{final_price:,.0f}.")
    return {"title": title, "description": " ".join(lines)}


def _day(timestamp):
    try:
        return datetime.fromisoformat(timestamp).strftime("%d %b %Y").lstrip("0")
    except (TypeError, ValueError):
        return None


def _present_review(report, row):
    """What the seller confirmed, next to what the AI proposed."""
    ai_grade = report["grade"]["grade"]
    ai_price = report["price"]["suggested_price"]
    done = row is not None and row["reviewed_at"] is not None
    grade = row["reviewed_grade"] if done else ai_grade
    price = row["final_price"] if done else ai_price
    formula = report["price"]
    if done and grade != ai_grade:
        formula = suggest_price(
            report["inputs"]["base_price"], grade, report["price"]["brand_tier"], load_config()
        )
    return {
        "done": done,
        "grade": grade,
        "price": price,
        "ai_grade": ai_grade,
        "ai_price": ai_price,
        "grade_changed": done and grade != ai_grade,
        "price_overridden": done and abs(price - formula["suggested_price"]) >= 0.5,
        "formula": formula,
        "note": row["review_note"] if done else None,
        "reviewed_on": _day(row["reviewed_at"]) if done else None,
        "possible_grades": report["grade"].get("possible_grades") or [ai_grade],
    }


def _present_result(assessment_id, report, row=None):
    profile = _garment_profile(report["views"])
    review = _present_review(report, row)
    views = []
    for name, view in report["views"].items():
        annotated = f"{name}_3_annotated.jpg"
        views.append({
            "name": name.title(),
            "image_url": _media_src(
                current_app.config["DATABASE"], assessment_id, annotated,
                fallback=annotated,
            ),
            "damage_pct": view["damage_pct"],
            "defects": view["defects"],
        })
    return {
        "id": assessment_id,
        "grade": report["grade"],
        "combined": report["combined"],
        "price": report["price"],
        "profile": profile,
        "review": review,
        "listing": _listing_copy(profile, review["grade"], review["price"]),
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
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
