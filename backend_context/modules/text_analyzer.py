import os
import re
from typing import Any

from modules.gemini_client import generate_json


DEFAULT_TEXT_ANALYSIS = {
    "claimed_event": "Unknown",
    "claimed_location": "Unknown",
    "claimed_date": "Unknown",
    "claimed_subject": "Unknown",
    "emotional_tone": "neutral",
    "key_claims": [],
}


def _text_analyzer_mode() -> str:
    return (os.getenv("TEXT_ANALYZER_MODE", "fast") or "fast").strip().lower()


def _extract_claimed_date(caption: str) -> str:
    text = caption or ""
    patterns = [
        r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b",
        r"\b\d{1,2}[/-]\d{1,2}[/-](?:19|20)\d{2}\b",
        r"\b(?:19|20)\d{2}\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(0)

    return DEFAULT_TEXT_ANALYSIS["claimed_date"]


def _extract_claimed_location(caption: str) -> str:
    text = " ".join((caption or "").split())
    match = re.search(r"\b(?:in|at|from)\s+([A-Za-z][A-Za-z\s,.-]{2,60})", text, flags=re.IGNORECASE)
    if not match:
        return DEFAULT_TEXT_ANALYSIS["claimed_location"]

    candidate = match.group(1).strip(" .,!?:;")
    candidate = re.split(
        r"\b(?:on|during|after|before|with|for|because|that|which|where)\b",
        candidate,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" ,.-")

    if not candidate:
        return DEFAULT_TEXT_ANALYSIS["claimed_location"]

    words = [word for word in candidate.split() if word]
    if not words:
        return DEFAULT_TEXT_ANALYSIS["claimed_location"]

    return " ".join(words[:4])


def _extract_claimed_event(caption: str) -> str:
    text = " ".join((caption or "").split())
    if not text:
        return DEFAULT_TEXT_ANALYSIS["claimed_event"]

    lowered = text.lower()
    keyword_map = {
        "flood": "Flood",
        "earthquake": "Earthquake",
        "fire": "Fire",
        "protest": "Protest",
        "war": "Conflict",
        "conflict": "Conflict",
        "explosion": "Explosion",
        "attack": "Attack",
        "storm": "Storm",
        "hurricane": "Storm",
        "celebration": "Celebration",
    }

    for keyword, event in keyword_map.items():
        if keyword in lowered:
            return event

    headline = re.split(r"[.!?]\s+", text, maxsplit=1)[0].strip()
    if not headline:
        return DEFAULT_TEXT_ANALYSIS["claimed_event"]

    tokens = re.findall(r"[A-Za-z0-9']+", headline)
    if not tokens:
        return DEFAULT_TEXT_ANALYSIS["claimed_event"]

    return " ".join(tokens[:8])


def _extract_emotional_tone(caption: str) -> str:
    text = (caption or "").lower()

    sensational_markers = {
        "shocking",
        "must watch",
        "you won't believe",
        "unbelievable",
        "exclusive",
        "viral",
    }
    alarming_markers = {
        "urgent",
        "breaking",
        "danger",
        "panic",
        "catastrophe",
        "warning",
    }

    if any(marker in text for marker in sensational_markers):
        return "sensationalist"
    if any(marker in text for marker in alarming_markers):
        return "alarming"
    return "neutral"


def _extract_key_claims(caption: str) -> list[str]:
    segments = [
        " ".join(part.split())
        for part in re.split(r"[.!?;\n]+", caption or "")
        if part and part.strip()
    ]

    claims: list[str] = []
    for segment in segments:
        cleaned = segment.strip()
        if len(cleaned) < 12:
            continue
        claims.append(cleaned[:180])
        if len(claims) >= 8:
            break

    return claims


def _fast_extract_caption_claims(caption: str) -> dict[str, Any]:
    return {
        "claimed_event": _extract_claimed_event(caption),
        "claimed_location": _extract_claimed_location(caption),
        "claimed_date": _extract_claimed_date(caption),
        "claimed_subject": DEFAULT_TEXT_ANALYSIS["claimed_subject"],
        "emotional_tone": _extract_emotional_tone(caption),
        "key_claims": _extract_key_claims(caption),
    }


def _normalize_response(data: dict[str, Any]) -> dict[str, Any]:
    claims = data.get("key_claims")
    if not isinstance(claims, list):
        claims = []

    return {
        "claimed_event": str(data.get("claimed_event") or DEFAULT_TEXT_ANALYSIS["claimed_event"]),
        "claimed_location": str(data.get("claimed_location") or DEFAULT_TEXT_ANALYSIS["claimed_location"]),
        "claimed_date": str(data.get("claimed_date") or DEFAULT_TEXT_ANALYSIS["claimed_date"]),
        "claimed_subject": str(data.get("claimed_subject") or DEFAULT_TEXT_ANALYSIS["claimed_subject"]),
        "emotional_tone": str(data.get("emotional_tone") or DEFAULT_TEXT_ANALYSIS["emotional_tone"]),
        "key_claims": [str(item) for item in claims][:8],
    }


async def extract_caption_claims(caption: str) -> dict[str, Any]:
    if _text_analyzer_mode() != "gemini":
        return _normalize_response(_fast_extract_caption_claims(caption))

    prompt = (
        "You are an AI claim extraction assistant.\n"
        "Extract factual claims from the provided caption text.\n"
        "Return ONLY a raw JSON object with no markdown, no code fences, and no extra keys.\n\n"
        "Required JSON schema:\n"
        "{\n"
        "  \"claimed_event\": \"string\",\n"
        "  \"claimed_location\": \"string\",\n"
        "  \"claimed_date\": \"string\",\n"
        "  \"claimed_subject\": \"string\",\n"
        "  \"emotional_tone\": \"neutral|alarming|sensationalist\",\n"
        "  \"key_claims\": [\"string\"]\n"
        "}\n\n"
        f"Caption to analyze:\n{caption}\n"
    )

    try:
        response = await generate_json(prompt=prompt, model="gemini-1.5-flash", timeout_seconds=10)
        return _normalize_response(response)
    except Exception:
        # Graceful fallback keeps the pipeline responsive if Gemini is slow or unavailable.
        return _normalize_response(_fast_extract_caption_claims(caption))
