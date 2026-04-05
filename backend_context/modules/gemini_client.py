import asyncio
import json
import os
import time
from typing import Any

import requests

GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/{api_version}/models/{model}:generateContent"
GEMINI_LIST_MODELS_ENDPOINT = "https://generativelanguage.googleapis.com/{api_version}/models"
DEFAULT_MODEL = "gemini-1.5-flash"
DEFAULT_FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash",
    "gemini-1.5-flash-latest",
]
_MODEL_DISCOVERY_TTL_SECONDS = 600
_discovered_models_cache: dict[str, tuple[float, list[str]]] = {}


class GeminiRequestError(RuntimeError):
    def __init__(self, model: str, status_code: int, message: str):
        super().__init__(f"Gemini request failed for model '{model}' with status {status_code}: {message}")
        self.model = model
        self.status_code = status_code


def _extract_json_from_text(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = text.replace("```json", "").replace("```", "").strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for idx, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            candidate, _ = decoder.raw_decode(text[idx:])
            if isinstance(candidate, dict):
                return candidate
        except json.JSONDecodeError:
            continue

    raise ValueError("Gemini response did not contain a valid JSON object.")


def _extract_error_message(response: requests.Response) -> str:
    try:
        payload = response.json()
        error_block = payload.get("error", {}) if isinstance(payload, dict) else {}
        message = str(error_block.get("message", "")).strip()
        if message:
            return message
    except Exception:
        pass

    text = (response.text or "").strip().replace("\n", " ")
    return text[:250] if text else "Unknown upstream error"


def _normalize_model_name(raw_name: str) -> str:
    normalized = (raw_name or "").strip()
    if normalized.startswith("models/"):
        return normalized.split("/", 1)[1]
    return normalized


def _resolve_api_versions() -> list[str]:
    preferred = os.getenv("GEMINI_API_VERSION", "v1beta").strip() or "v1beta"
    configured = [
        item.strip()
        for item in os.getenv("GEMINI_API_VERSIONS", "").split(",")
        if item.strip()
    ]

    versions: list[str] = []
    for version in [preferred, *configured, "v1beta", "v1"]:
        if version not in versions:
            versions.append(version)

    return versions


def _discover_models_enabled() -> bool:
    return os.getenv("GEMINI_AUTO_DISCOVER_MODELS", "1").strip().lower() in {"1", "true", "yes", "on"}


def _list_models_sync(api_version: str, timeout_seconds: int = 20) -> list[str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return []

    try:
        response = requests.get(
            GEMINI_LIST_MODELS_ENDPOINT.format(api_version=api_version),
            headers={"x-goog-api-key": api_key},
            timeout=timeout_seconds,
        )
    except requests.RequestException:
        return []

    if response.status_code >= 400:
        return []

    try:
        payload = response.json()
    except ValueError:
        return []

    models = payload.get("models", []) if isinstance(payload, dict) else []
    if not isinstance(models, list):
        return []

    discovered: list[str] = []
    for item in models:
        if not isinstance(item, dict):
            continue

        methods = item.get("supportedGenerationMethods", [])
        if isinstance(methods, list) and "generateContent" not in methods:
            continue

        model_name = _normalize_model_name(str(item.get("name", "")))
        if model_name and model_name not in discovered:
            discovered.append(model_name)

    def rank(name: str) -> tuple[int, int]:
        lowered = name.lower()
        priority = 50
        if "flash" in lowered:
            priority -= 20
        if "lite" in lowered:
            priority -= 5
        if "preview" in lowered:
            priority += 10
        if "exp" in lowered:
            priority += 5
        return (priority, len(name))

    return sorted(discovered, key=rank)


def _get_discovered_models(api_version: str) -> list[str]:
    if not _discover_models_enabled():
        return []

    now = time.time()
    cached = _discovered_models_cache.get(api_version)
    if cached and (now - cached[0]) < _MODEL_DISCOVERY_TTL_SECONDS:
        return list(cached[1])

    discovered = _list_models_sync(api_version=api_version)
    _discovered_models_cache[api_version] = (now, discovered)
    return list(discovered)


def _resolve_candidate_models(requested_model: str | None) -> list[str]:
    configured_primary = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    configured_fallbacks = [
        item.strip()
        for item in os.getenv("GEMINI_FALLBACK_MODELS", ",".join(DEFAULT_FALLBACK_MODELS)).split(",")
        if item.strip()
    ]

    candidates: list[str] = []
    for name in [requested_model or "", configured_primary, *configured_fallbacks]:
        model_name = name.strip()
        if not model_name or model_name in candidates:
            continue
        candidates.append(model_name)

    return candidates


def get_gemini_config_status() -> dict[str, Any]:
    return {
        "api_key_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "preferred_model": os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
        "api_version": os.getenv("GEMINI_API_VERSION", "v1beta").strip() or "v1beta",
        "api_versions": _resolve_api_versions(),
        "auto_discover_models": _discover_models_enabled(),
    }


def _generate_content_sync(
    prompt: str,
    model: str = DEFAULT_MODEL,
    inline_data: dict[str, str] | None = None,
    timeout_seconds: int = 45,
    api_version: str | None = None,
) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    resolved_api_version = api_version or os.getenv("GEMINI_API_VERSION", "v1beta").strip() or "v1beta"

    parts: list[dict[str, Any]] = [{"text": prompt}]
    if inline_data:
        parts.append({"inline_data": inline_data})

    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }

    try:
        response = requests.post(
            GEMINI_ENDPOINT.format(api_version=resolved_api_version, model=model),
            headers={"x-goog-api-key": api_key},
            json=payload,
            timeout=timeout_seconds,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Gemini request transport error for model '{model}': {exc}") from exc

    if response.status_code >= 400:
        raise GeminiRequestError(model=model, status_code=response.status_code, message=_extract_error_message(response))

    data = response.json()
    candidates = data.get("candidates", [])
    if not candidates:
        raise RuntimeError("Gemini returned no candidates.")

    parts = candidates[0].get("content", {}).get("parts", [])
    text_chunks = [part.get("text", "") for part in parts if isinstance(part, dict)]
    merged_text = "\n".join(chunk for chunk in text_chunks if chunk).strip()
    if not merged_text:
        raise RuntimeError("Gemini returned an empty response body.")

    return merged_text


async def generate_json(
    prompt: str,
    model: str = DEFAULT_MODEL,
    inline_data: dict[str, str] | None = None,
    timeout_seconds: int = 45,
) -> dict[str, Any]:
    errors: list[str] = []
    api_versions = _resolve_api_versions()

    for api_version in api_versions:
        model_candidates = _resolve_candidate_models(model)
        for discovered in _get_discovered_models(api_version):
            normalized = _normalize_model_name(discovered)
            if normalized and normalized not in model_candidates:
                model_candidates.append(normalized)

        for candidate_model in model_candidates:
            try:
                raw_text = await asyncio.to_thread(
                    _generate_content_sync,
                    prompt,
                    candidate_model,
                    inline_data,
                    timeout_seconds,
                    api_version,
                )
                return _extract_json_from_text(raw_text)
            except (GeminiRequestError, RuntimeError, ValueError) as exc:
                errors.append(f"{api_version}/{candidate_model}: {exc}")

    if not errors:
        raise RuntimeError("No Gemini model candidates available.")

    raise RuntimeError("All Gemini attempts failed. " + " | ".join(errors[:3]))
