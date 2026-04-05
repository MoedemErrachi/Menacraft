import base64
from io import BytesIO
import os
from typing import Any

from PIL import Image

from modules.gemini_client import generate_json


DEFAULT_IMAGE_ANALYSIS = {
    "scene_description": "Unable to determine scene details.",
    "event_type": "Unknown",
    "setting": "Unknown",
    "visible_text": "None detected",
    "time_period_estimate": "Unknown",
    "detected_location_clues": "Unknown",
}


def _detect_mime_type(image_bytes: bytes) -> str:
    with Image.open(BytesIO(image_bytes)) as image:
        img_format = (image.format or "").upper()

    if img_format == "PNG":
        return "image/png"
    if img_format == "WEBP":
        return "image/webp"
    return "image/jpeg"


def _normalize_response(data: dict[str, Any]) -> dict[str, str]:
    return {
        "scene_description": str(data.get("scene_description") or DEFAULT_IMAGE_ANALYSIS["scene_description"]),
        "event_type": str(data.get("event_type") or DEFAULT_IMAGE_ANALYSIS["event_type"]),
        "setting": str(data.get("setting") or DEFAULT_IMAGE_ANALYSIS["setting"]),
        "visible_text": str(data.get("visible_text") or DEFAULT_IMAGE_ANALYSIS["visible_text"]),
        "time_period_estimate": str(data.get("time_period_estimate") or DEFAULT_IMAGE_ANALYSIS["time_period_estimate"]),
        "detected_location_clues": str(data.get("detected_location_clues") or DEFAULT_IMAGE_ANALYSIS["detected_location_clues"]),
    }


async def analyze_image_with_gemini(image_bytes: bytes) -> dict[str, str]:
    mime_type = _detect_mime_type(image_bytes)
    b64_data = base64.b64encode(image_bytes).decode("utf-8")

    prompt = """
You are an AI image context analyst for misinformation detection.
Analyze the image and return ONLY a raw JSON object with no markdown, no code fences, and no extra keys.

Required JSON schema:
{
  "scene_description": "string",
  "event_type": "string",
  "setting": "string",
  "visible_text": "string",
  "time_period_estimate": "string",
  "detected_location_clues": "string"
}

Guidelines:
- scene_description: summarize what is visible and happening.
- event_type: infer one event category (flood, protest, fire, accident, conflict, celebration, etc.).
- setting: indoor/outdoor and relevant environment clues.
- visible_text: signs, logos, flags, banners, license plates, or OCR-like text.
- time_period_estimate: likely era/year range if possible, otherwise "Unknown".
- detected_location_clues: architecture, language, weather, terrain, and cultural hints.
""".strip()

    timeout_seconds = float(os.getenv("IMAGE_ANALYZER_TIMEOUT_SECONDS", "12") or 12)

    response = await generate_json(
        prompt=prompt,
        model="gemini-1.5-flash",
        inline_data={"mime_type": mime_type, "data": b64_data},
        timeout_seconds=timeout_seconds,
    )
    return _normalize_response(response)
