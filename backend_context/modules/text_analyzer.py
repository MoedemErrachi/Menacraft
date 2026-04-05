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

    response = await generate_json(prompt=prompt, model="gemini-1.5-flash")
    return _normalize_response(response)
