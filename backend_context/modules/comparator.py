import json
import os
from typing import Any

from modules.gemini_client import generate_json


DEFAULT_COMPARISON = {
    "event_match": {"match": False, "explanation": "Insufficient evidence to determine event alignment."},
    "location_match": {"match": False, "explanation": "Insufficient evidence to determine location alignment."},
    "time_match": {"match": False, "explanation": "Insufficient evidence to determine temporal alignment."},
    "contradictions": [],
    "llm_consistency_score": 50,
    "verdict_reasoning": "The available signals are mixed or incomplete.",
}


def _is_claim_provided(value: str | None) -> bool:
    if value is None:
        return False

    normalized = str(value).strip().lower()
    return bool(normalized and normalized not in {"unknown", "null", "none", "n/a", "na"})


def _filter_contradictions(
    contradictions: list[str],
    evaluate_location: bool,
    evaluate_time: bool,
) -> list[str]:
    filtered: list[str] = []
    location_markers = ("location", "place", "city", "country", "region")
    time_markers = ("time", "date", "year", "timeline", "temporal")

    for item in contradictions:
        lowered = item.lower()
        if not evaluate_location and any(marker in lowered for marker in location_markers):
            continue
        if not evaluate_time and any(marker in lowered for marker in time_markers):
            continue
        filtered.append(item)

    return filtered


def _normalize_match_block(block: Any, fallback: str) -> dict[str, Any]:
    if not isinstance(block, dict):
        return {"match": False, "explanation": fallback}

    return {
        "match": bool(block.get("match", False)),
        "explanation": str(block.get("explanation") or fallback),
    }


def _normalize_response(data: dict[str, Any]) -> dict[str, Any]:
    contradictions = data.get("contradictions")
    if not isinstance(contradictions, list):
        contradictions = []

    score = data.get("llm_consistency_score", 50)
    try:
        score = int(score)
    except (TypeError, ValueError):
        score = 50

    score = max(0, min(100, score))

    return {
        "event_match": _normalize_match_block(
            data.get("event_match"),
            DEFAULT_COMPARISON["event_match"]["explanation"],
        ),
        "location_match": _normalize_match_block(
            data.get("location_match"),
            DEFAULT_COMPARISON["location_match"]["explanation"],
        ),
        "time_match": _normalize_match_block(
            data.get("time_match"),
            DEFAULT_COMPARISON["time_match"]["explanation"],
        ),
        "contradictions": [str(item) for item in contradictions][:10],
        "llm_consistency_score": score,
        "verdict_reasoning": str(data.get("verdict_reasoning") or DEFAULT_COMPARISON["verdict_reasoning"]),
    }


async def compare_context(
    image_analysis: dict[str, Any],
    caption_analysis: dict[str, Any],
    claimed_date: str | None,
    claimed_location: str | None,
) -> dict[str, Any]:
    evaluate_time = _is_claim_provided(claimed_date)
    evaluate_location = _is_claim_provided(claimed_location)

    prompt = f"""
You are a context fact-checking assistant.
Compare the image analysis and caption claim analysis to determine contextual consistency.
Return ONLY a raw JSON object with no markdown, no code fences, and no extra keys.

Required JSON schema:
{{
  "event_match": {{"match": true, "explanation": "string"}},
  "location_match": {{"match": true, "explanation": "string"}},
  "time_match": {{"match": true, "explanation": "string"}},
  "contradictions": ["string"],
  "llm_consistency_score": 0,
  "verdict_reasoning": "string"
}}

Rules:
- llm_consistency_score is integer between 0 and 100 where higher means more consistent.
- contradictions should list concrete mismatches only.
- If uncertain, be explicit in explanations.
- If "evaluate_location" is false, set location_match.match=true with explanation "Not evaluated: claimed location not provided." and do not add location-based contradictions.
- If "evaluate_time" is false, set time_match.match=true with explanation "Not evaluated: claimed date not provided." and do not add time/date-based contradictions.

Image analysis JSON:
{json.dumps(image_analysis, ensure_ascii=False)}

Caption analysis JSON:
{json.dumps(caption_analysis, ensure_ascii=False)}

Optional user-provided context:
{{
  "claimed_date": {json.dumps(claimed_date)},
  "claimed_location": {json.dumps(claimed_location)},
  "evaluate_time": {json.dumps(evaluate_time)},
  "evaluate_location": {json.dumps(evaluate_location)}
}}
""".strip()

    timeout_seconds = float(os.getenv("COMPARATOR_TIMEOUT_SECONDS", "10") or 10)
    response = await generate_json(
        prompt=prompt,
        model="gemini-1.5-flash",
        timeout_seconds=timeout_seconds,
    )
    normalized = _normalize_response(response)

    if not evaluate_location:
        normalized["location_match"] = {
            "match": True,
            "explanation": "Not evaluated: claimed location not provided.",
        }

    if not evaluate_time:
        normalized["time_match"] = {
            "match": True,
            "explanation": "Not evaluated: claimed date not provided.",
        }

    normalized["contradictions"] = _filter_contradictions(
        [str(item) for item in normalized.get("contradictions", [])],
        evaluate_location=evaluate_location,
        evaluate_time=evaluate_time,
    )[:10]

    return normalized
