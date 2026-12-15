
import json
import logging
import os
import time

import cv2
import numpy as np

from google import genai
from google.genai import errors, types


MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
# Tried in order when the main model is overloaded or out of quota. Each
# model has its own capacity and free quota, so a spike on one rarely hits all.
FALLBACK_MODELS = os.getenv(
    "GEMINI_FALLBACK_MODELS", "gemini-3.1-flash-lite,gemini-2.5-flash"
)
# Errors that mean "this model cannot serve you right now"; another might.
SWITCH_MODEL_CODES = {429, 500, 502, 503, 504}
BUSY_COOLDOWN_S = 120    # skip a busy model for this long before trying it again
MAX_SIDE = 1600          # photos are shrunk to this before upload
REQUEST_TIMEOUT_MS = 90_000
NETWORK_ATTEMPTS = 3

logger = logging.getLogger(__name__)

# model name -> time.monotonic() until which it is treated as busy
_busy_until = {}


def _model_chain():
    """Models to try, main one first, recently busy ones moved to the end."""
    names = [MODEL_NAME] + [m.strip() for m in FALLBACK_MODELS.split(",")]
    names = list(dict.fromkeys(n for n in names if n))
    now = time.monotonic()
    return sorted(names, key=lambda n: _busy_until.get(n, 0) > now)


def clean_api_key(raw):
    """Recover the key from common copy-paste mistakes in hosting dashboards.

    Handles a pasted "GEMINI_API_KEY=..." prefix, a whole .env file pasted
    into the value box, surrounding quotes, and invisible characters.
    """
    if not raw:
        return ""
    lines = [line.strip() for line in str(raw).splitlines() if line.strip()]
    chosen = next((l for l in lines if l.upper().startswith("GEMINI_API_KEY")), None)
    if chosen is None:
        chosen = next((l for l in lines if "=" not in l), lines[0] if lines else "")
    if "=" in chosen and chosen.split("=", 1)[0].strip().upper().endswith("API_KEY"):
        chosen = chosen.split("=", 1)[1]
    chosen = chosen.strip().strip("\"'`")
    # API keys are plain printable ASCII with no spaces.
    return "".join(ch for ch in chosen if 33 <= ord(ch) <= 126)


def _is_network_error(exc):
    """True for connection drops and timeouts from the HTTP layer."""
    module = type(exc).__module__ or ""
    return module.startswith(("httpx", "httpcore")) or isinstance(
        exc, (ConnectionError, TimeoutError)
    )


def _prepare_image(image_bytes, mime_type):
    """Shrink large photos so the upload is small and quick."""
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return image_bytes, mime_type
    height, width = image.shape[:2]
    scale = MAX_SIDE / max(height, width)
    if scale < 1:
        image = cv2.resize(
            image, (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    elif len(image_bytes) < 1_500_000:
        return image_bytes, mime_type
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        return image_bytes, mime_type
    return encoded.tobytes(), "image/jpeg"

PROMPT = """
You are a clothing quality inspector for a second-hand clothing marketplace.

Inspect the uploaded garment photograph carefully.

Return ONLY valid JSON with this structure:

{
  "garment_type": "shirt",
  "category": "topwear",
  "colour": "blue",
  "brand": "unknown",
  "visible_condition": "Good",
  "defects": [
    {
      "type": "stain",
      "description": "Small stain near the lower front",
      "severity": "minor",
      "estimated_area_percent": 0.5,
      "confidence": 0.85
    }
  ],
  "wear_observations": ["Slight fading"],
  "overall_observation": "The garment appears to be in good condition",
  "image_quality": "good",
  "needs_human_review": false
}

Rules:
- Only report defects that are actually visible.
- Possible defect types: hole, stain, tear, fading, pilling,
  loose_thread, damaged_fastening, other.
- Severity must be minor, moderate or severe.
- estimated_area_percent is a rough visual estimate, NOT a
  pixel measurement. Use 0 when area cannot be estimated.
- Confidence must be between 0 and 1.
- Do not invent a brand. Use unknown if it cannot be identified.
- Mention limitations when the photo is unclear or incomplete.
- Do not claim to detect smell, hidden damage or fabric strength.
"""


class GeminiGarmentInspector:
    def __init__(self):
        api_key = clean_api_key(os.getenv("GEMINI_API_KEY"))

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing from environment variables."
            )

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=REQUEST_TIMEOUT_MS,
                retry_options=types.HttpRetryOptions(attempts=3),
            ),
        )

    def inspect(self, image_path):
        extension = os.path.splitext(image_path)[1].lower()

        mime_types = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
        }

        if extension not in mime_types:
            raise ValueError("Unsupported image format.")

        with open(image_path, "rb") as image_file:
            image_data = image_file.read()

        image_data, mime_type = _prepare_image(image_data, mime_types[extension])

        response = self._generate_with_fallback(image_data, mime_type)

        try:
            result = json.loads(response.text)
        except (json.JSONDecodeError, TypeError) as exc:
            raise RuntimeError(
                "Gemini returned an invalid assessment. Please try again."
            ) from exc

        required_fields = {
            "garment_type",
            "category",
            "colour",
            "defects",
            "visible_condition",
            "overall_observation",
        }

        if not isinstance(result, dict) or not required_fields.issubset(result):
            raise RuntimeError("Gemini returned an incomplete assessment.")

        if not isinstance(result["defects"], list):
            raise RuntimeError("Gemini returned an invalid defects list.")

        return result

    def _generate_with_fallback(self, image_data, mime_type):
        """Ask the main model; if it is overloaded, move on to the fallbacks.

        If every model fails, the main model's error is raised so the seller
        sees the real reason (busy, quota, bad key...).
        """
        first_error = None
        for model in _model_chain():
            try:
                response = self._generate(model, image_data, mime_type)
            except errors.APIError as exc:
                is_main = model == MODEL_NAME
                if first_error is None or is_main:
                    first_error = exc
                if exc.code in SWITCH_MODEL_CODES:
                    _busy_until[model] = time.monotonic() + BUSY_COOLDOWN_S
                    logger.warning("Gemini model %s unavailable (%s), trying next",
                                   model, exc.code)
                    continue
                # A fallback that does not exist for this key is skipped;
                # a wrong main model is a setup error the seller must see.
                if exc.code == 404 and not is_main:
                    logger.warning("Fallback Gemini model %s not found, skipping", model)
                    continue
                raise
            _busy_until.pop(model, None)
            if model != MODEL_NAME:
                logger.info("Assessed with fallback Gemini model %s", model)
            return response
        raise first_error

    def _generate(self, model, image_data, mime_type):
        """One model call, retried on dropped connections."""
        for attempt in range(1, NETWORK_ATTEMPTS + 1):
            try:
                return self.client.models.generate_content(
                    model=model,
                    contents=[
                        PROMPT,
                        types.Part.from_bytes(data=image_data, mime_type=mime_type),
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
            except Exception as exc:
                if not _is_network_error(exc) or attempt == NETWORK_ATTEMPTS:
                    raise
                logger.warning("Gemini network error (%s), retrying %d/%d",
                               type(exc).__name__, attempt, NETWORK_ATTEMPTS)
                time.sleep(1.5 * attempt)
