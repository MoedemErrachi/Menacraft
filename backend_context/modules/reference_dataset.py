from __future__ import annotations

import html
import json
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
from PIL import Image
import requests

DEFAULT_REFERENCE_COMPARISON: dict[str, Any] = {
    "enabled": False,
    "matched": False,
    "reuse_risk": "low",
    "match_count": 0,
    "best_match": None,
    "matches": [],
    "date_mismatch_penalty": 0,
    "location_mismatch_penalty": 0,
    "event_mismatch_penalty": 0,
    "note": "Reference dataset comparison is disabled.",
}

_cache_lock = threading.Lock()
_cached_signature: tuple[str, int] | None = None
_cached_records: list[dict[str, Any]] = []
_web_cache_lock = threading.Lock()
_web_reference_cache: dict[str, tuple[float, list[dict[str, str]]]] = {}


def _reference_mode() -> str:
    raw = os.getenv("REFERENCE_SOURCE_MODE", "web").strip().lower()
    if raw in {"local", "file"}:
        return "local"
    return "web"


def _web_cache_ttl_seconds() -> float:
    raw = os.getenv("REFERENCE_WEB_CACHE_TTL_SECONDS", "180").strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 180.0


def _get_cached_web_references(query: str, max_results: int) -> list[dict[str, str]] | None:
    ttl = _web_cache_ttl_seconds()
    if ttl <= 0:
        return None

    key = query.strip().lower()
    now = time.time()
    with _web_cache_lock:
        entry = _web_reference_cache.get(key)
        if not entry:
            return None

        expires_at, items = entry
        if expires_at < now:
            _web_reference_cache.pop(key, None)
            return None

        return [dict(item) for item in items[:max_results]]


def _set_cached_web_references(query: str, items: list[dict[str, str]]) -> None:
    ttl = _web_cache_ttl_seconds()
    if ttl <= 0:
        return

    key = query.strip().lower()
    with _web_cache_lock:
        _web_reference_cache[key] = (time.time() + ttl, [dict(item) for item in items[:12]])


def _search_google_news_rss_sync(query: str, max_results: int = 8) -> list[dict[str, str]]:
    response = requests.get(
        "https://news.google.com/rss/search",
        params={
            "q": query,
            "hl": "en-US",
            "gl": "US",
            "ceid": "US:en",
        },
        timeout=25,
    )
    response.raise_for_status()

    root = ET.fromstring(response.text)
    items: list[dict[str, str]] = []
    for node in root.findall(".//item"):
        title = str(node.findtext("title") or "").strip() or "Unknown title"
        link = str(node.findtext("link") or "").strip()
        pub_date = str(node.findtext("pubDate") or "").strip()
        description_html = str(node.findtext("description") or "").strip()
        description = html.unescape(re.sub(r"<[^>]+>", " ", description_html)).strip()

        snippet_parts = [part for part in [pub_date, description] if part]
        snippet = " | ".join(snippet_parts)

        display_link = ""
        if link.startswith("http"):
            display_link = urlparse(link).netloc

        if not (title or link):
            continue

        items.append(
            {
                "title": title,
                "snippet": snippet,
                "link": link,
                "display_link": display_link,
            }
        )

        if len(items) >= max_results:
            break

    return items


def _clean_optional_claim(value: str | None) -> str:
    if value is None:
        return ""

    normalized = str(value).strip()
    lowered = normalized.lower()
    if not normalized or lowered in {"unknown", "null", "none", "n/a", "na"}:
        return ""

    return normalized


def _is_enabled(value: str, default: bool = True) -> bool:
    normalized = value.strip().lower()
    if not normalized:
        return default
    return normalized in {"1", "true", "yes", "on"}


def _backend_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _dataset_path() -> Path:
    configured = os.getenv("REFERENCE_DATASET_PATH", "data/reference_dataset.json").strip()
    if not configured:
        configured = "data/reference_dataset.json"

    candidate = Path(configured)
    if not candidate.is_absolute():
        candidate = (_backend_root() / candidate).resolve()

    return candidate


def _normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", (value or "").lower()).strip()


def _token_set(value: str) -> set[str]:
    return {token for token in _normalize_text(value).split() if len(token) > 1}


def _jaccard_similarity(left: str, right: str) -> float:
    left_tokens = _token_set(left)
    right_tokens = _token_set(right)
    if not left_tokens or not right_tokens:
        return 0.0

    intersection = len(left_tokens.intersection(right_tokens))
    union = len(left_tokens.union(right_tokens))
    if union == 0:
        return 0.0
    return float(intersection / union)


def _extract_year(value: str | None) -> int | None:
    if not value:
        return None

    match = re.search(r"(?:19|20)\d{2}", str(value))
    if not match:
        return None

    try:
        return int(match.group(0))
    except ValueError:
        return None


def _build_web_reference_query(
    caption_analysis: dict[str, Any],
    claimed_date: str | None,
    claimed_location: str | None,
    image_analysis: dict[str, Any],
) -> str:
    event = str(caption_analysis.get("claimed_event") or "").strip()
    if not event or event.lower() == "unknown":
        event = str(image_analysis.get("event_type") or "").strip()

    location = _clean_optional_claim(claimed_location)
    year = _extract_year(_clean_optional_claim(claimed_date))

    event_part = " ".join(event.split()[:8]).strip()
    year_part = str(year) if year is not None else ""

    parts = [event_part, location, year_part, "news", "report"]
    cleaned_parts: list[str] = []
    seen: set[str] = set()
    for part in parts:
        normalized = part.strip()
        if not normalized or normalized.lower() == "unknown":
            continue
        key = normalized.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned_parts.append(normalized)

    return " ".join(cleaned_parts)[:220] or "news event verification"


def _search_web_references_sync(query: str, max_results: int = 8) -> list[dict[str, str]]:
    cached = _get_cached_web_references(query, max_results=max_results)
    if cached is not None:
        return cached

    errors: list[str] = []
    rate_limited = False
    items: list[dict[str, str]] = []

    try:
        response = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
                )
            },
            timeout=25,
        )
        response.raise_for_status()

        body = response.text
        lowered = body.lower()
        ddg_challenge = response.status_code == 202 or (
            ("anomaly" in lowered or "challenge" in lowered)
            and "result__a" not in lowered
        )

        result_blocks = [] if ddg_challenge else re.split(r'<div class="result results_links[^\"]*">', body)

        for block in result_blocks[1:]:
            title_match = re.search(r'<a[^>]*class="result__a"[^>]*>(.*?)</a>', block, flags=re.S)
            href_match = re.search(r'<a[^>]*class="result__a"[^>]*href="([^"]+)"', block)
            snippet_match = re.search(
                r'<(?:a|div)[^>]*class="result__snippet"[^>]*>(.*?)</(?:a|div)>',
                block,
                flags=re.S,
            )

            title_html = title_match.group(1) if title_match else ""
            snippet_html = snippet_match.group(1) if snippet_match else ""
            href = href_match.group(1).strip() if href_match else ""

            title = html.unescape(re.sub(r"<[^>]+>", " ", title_html)).strip()
            snippet = html.unescape(re.sub(r"<[^>]+>", " ", snippet_html)).strip()

            if href.startswith("//"):
                href = f"https:{href}"
            if href.startswith("/") and "uddg=" in href:
                encoded = re.search(r"[?&]uddg=([^&]+)", href)
                if encoded:
                    href = requests.utils.unquote(encoded.group(1))

            display_link = ""
            if href.startswith("http"):
                display_link = re.sub(r"^https?://", "", href).split("/")[0]

            if not (title or snippet or href):
                continue

            items.append(
                {
                    "title": title or "Unknown title",
                    "snippet": snippet,
                    "link": href,
                    "display_link": display_link,
                }
            )
            if len(items) >= max_results:
                break
    except requests.RequestException:
        errors.append("ddg")

    if items:
        _set_cached_web_references(query, items)
        return items[:max_results]

    try:
        gdelt_response = requests.get(
            "https://api.gdeltproject.org/api/v2/doc/doc",
            params={
                "query": query,
                "mode": "ArtList",
                "maxrecords": max_results,
                "format": "json",
                "sort": "DateDesc",
            },
            timeout=25,
        )

        if gdelt_response.status_code == 429:
            rate_limited = True
        gdelt_response.raise_for_status()

        gdelt_payload = gdelt_response.json()
        articles = gdelt_payload.get("articles", []) if isinstance(gdelt_payload, dict) else []
        if not isinstance(articles, list):
            articles = []

        for article in articles[:max_results]:
            if not isinstance(article, dict):
                continue

            title = str(article.get("title", "")).strip() or "Unknown title"
            link = str(article.get("url", "")).strip()
            seen = str(article.get("seendate", "")).strip()
            social = str(article.get("socialimage", "")).strip()

            snippet_bits = [bit for bit in [seen, social] if bit and bit.lower() != "none"]
            snippet = " | ".join(snippet_bits)

            display_link = ""
            if link.startswith("http"):
                display_link = urlparse(link).netloc

            if not (title or link):
                continue

            items.append(
                {
                    "title": title,
                    "snippet": snippet,
                    "link": link,
                    "display_link": display_link,
                }
            )
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status == 429:
            rate_limited = True
        else:
            errors.append("gdelt-http")
    except requests.RequestException:
        errors.append("gdelt")

    if items:
        _set_cached_web_references(query, items)
        return items[:max_results]

    try:
        items = _search_google_news_rss_sync(query, max_results=max_results)
    except Exception:
        items = []
        errors.append("google-rss")

    if items:
        _set_cached_web_references(query, items)
        return items[:max_results]

    if rate_limited:
        raise RuntimeError("Web reference providers are temporarily rate-limited. Please retry in a minute.")

    if errors:
        raise RuntimeError("Web reference lookup failed temporarily.")

    return []


def _location_similarity(location_hint: str, text: str) -> float:
    normalized_hint = _normalize_text(location_hint)
    normalized_text = _normalize_text(text)
    if not normalized_hint:
        return 1.0
    if normalized_hint in normalized_text:
        return 1.0

    hint_tokens = [token for token in normalized_hint.split() if len(token) >= 3]
    if not hint_tokens:
        hint_tokens = [token for token in normalized_hint.split() if token]
    if not hint_tokens:
        return 0.0

    hits = sum(1 for token in hint_tokens if token in normalized_text)
    return float(hits / len(hint_tokens))


def _compare_against_web_references(
    caption_analysis: dict[str, Any],
    claimed_date: str | None,
    claimed_location: str | None,
    image_analysis: dict[str, Any],
) -> dict[str, Any]:
    claimed_event = str(caption_analysis.get("claimed_event") or "").strip()
    if not claimed_event or claimed_event.lower() == "unknown":
        claimed_event = str(image_analysis.get("event_type") or "").strip()

    location_hint = _clean_optional_claim(claimed_location)
    claimed_year = _extract_year(_clean_optional_claim(claimed_date))

    query = _build_web_reference_query(
        caption_analysis=caption_analysis,
        claimed_date=claimed_date,
        claimed_location=claimed_location,
        image_analysis=image_analysis,
    )

    try:
        web_items = _search_web_references_sync(query, max_results=8)
    except Exception as exc:
        payload = dict(DEFAULT_REFERENCE_COMPARISON)
        payload["enabled"] = True
        lowered = str(exc).strip().lower()
        if "rate-limit" in lowered or "rate limited" in lowered or "429" in lowered:
            payload["note"] = "Web reference lookup temporarily rate-limited. Please retry in a minute."
        else:
            payload["note"] = "Web reference lookup failed temporarily. Please retry."
        return payload

    if not web_items:
        payload = dict(DEFAULT_REFERENCE_COMPARISON)
        payload["enabled"] = True
        payload["note"] = "No known web references were found for this claim."
        return payload

    candidates: list[dict[str, Any]] = []
    for idx, item in enumerate(web_items):
        title = str(item.get("title", ""))
        snippet = str(item.get("snippet", ""))
        url = str(item.get("link", ""))
        source = str(item.get("display_link", "")).strip()
        text_blob = f"{title} {snippet}".strip()

        event_similarity = _jaccard_similarity(claimed_event, text_blob)
        location_similarity = _location_similarity(location_hint, text_blob)

        if location_hint:
            context_similarity = (event_similarity * 0.7) + (location_similarity * 0.3)
        else:
            context_similarity = event_similarity

        combined_similarity = context_similarity
        reference_year = _extract_year(text_blob)

        candidates.append(
            {
                "id": f"web-ref-{idx + 1}",
                "title": title or f"Web reference {idx + 1}",
                "source": source or "Web reference",
                "url": url,
                "date": str(reference_year) if reference_year is not None else "Unknown",
                "event": claimed_event or "Unknown",
                "location": location_hint or "Unknown",
                "image_similarity": round(combined_similarity, 3),
                "context_similarity": round(context_similarity, 3),
                "combined_similarity": round(combined_similarity, 3),
                "event_similarity": round(event_similarity, 3),
                "location_similarity": round(location_similarity, 3),
            }
        )

    candidates.sort(key=lambda item: item.get("combined_similarity", 0.0), reverse=True)

    best_match = candidates[0] if candidates else None
    match_threshold = float(os.getenv("REFERENCE_WEB_MATCH_THRESHOLD", "0.45") or 0.45)
    matched = bool(best_match and float(best_match.get("context_similarity", 0.0)) >= match_threshold)

    date_penalty = 0
    location_penalty = 0
    event_penalty = 0

    if matched and best_match:
        reference_year = _extract_year(best_match.get("date"))
        if claimed_year is not None and reference_year is not None:
            if reference_year <= claimed_year - 2:
                date_penalty = 18
            elif reference_year < claimed_year:
                date_penalty = 10

        location_score = float(best_match.get("location_similarity", 0.0))
        event_score = float(best_match.get("event_similarity", 0.0))

        if location_hint:
            if location_score < 0.2:
                location_penalty = 14
            elif location_score < 0.45:
                location_penalty = 7

        if claimed_event:
            if event_score < 0.2:
                event_penalty = 14
            elif event_score < 0.45:
                event_penalty = 7

    total_penalty = date_penalty + location_penalty + event_penalty

    reuse_risk = "low"
    if matched and total_penalty >= 22:
        reuse_risk = "high"
    elif matched and total_penalty >= 9:
        reuse_risk = "medium"

    if not matched:
        note = "Web references were found, but no strong known-reference match was confirmed."
    elif total_penalty > 0:
        note = "Known web reference match found with conflicting context signals."
    else:
        note = "Known web reference match found with context that appears consistent."

    return {
        "enabled": True,
        "matched": matched,
        "reuse_risk": reuse_risk,
        "match_count": len(candidates),
        "best_match": best_match,
        "matches": candidates[:3],
        "date_mismatch_penalty": date_penalty,
        "location_mismatch_penalty": location_penalty,
        "event_mismatch_penalty": event_penalty,
        "note": note,
    }


def _dhash(image: Image.Image, hash_size: int = 16) -> np.ndarray:
    grayscale = image.convert("L")
    resized = grayscale.resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32)
    diff = pixels[:, 1:] > pixels[:, :-1]
    return diff.flatten().astype(np.uint8)


def _hamming_similarity(left: np.ndarray, right: np.ndarray) -> float:
    if left.size == 0 or right.size == 0 or left.shape != right.shape:
        return 0.0

    distance = int(np.count_nonzero(left != right))
    return float(1.0 - (distance / left.size))


def _safe_load_hash(image_path: Path) -> np.ndarray | None:
    try:
        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            return _dhash(rgb)
    except Exception:
        return None


def _load_dataset_records() -> tuple[list[dict[str, Any]], str]:
    dataset_path = _dataset_path()
    if not dataset_path.exists():
        return [], f"Reference dataset file not found at {dataset_path}."

    signature = (str(dataset_path.resolve()), dataset_path.stat().st_mtime_ns)
    with _cache_lock:
        global _cached_signature, _cached_records
        if _cached_signature == signature:
            return list(_cached_records), ""

    try:
        raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [], f"Reference dataset read error: {exc}"

    if not isinstance(raw, list):
        return [], "Reference dataset must be a JSON array."

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            continue

        record_id = str(item.get("id") or f"ref-{idx + 1}").strip()
        title = str(item.get("title") or "Reference item").strip()
        event = str(item.get("event") or "").strip()
        location = str(item.get("location") or "").strip()
        date = str(item.get("date") or "").strip()
        source = str(item.get("source") or "").strip()

        image_hash = None
        resolved_path = ""
        raw_image_path = str(item.get("image_path") or "").strip()
        if raw_image_path:
            image_path = Path(raw_image_path)
            if not image_path.is_absolute():
                image_path = (dataset_path.parent / image_path).resolve()
            if image_path.exists():
                image_hash = _safe_load_hash(image_path)
                resolved_path = str(image_path)

        if image_hash is None and not event and not location:
            continue

        records.append(
            {
                "id": record_id,
                "title": title,
                "event": event,
                "location": location,
                "date": date,
                "source": source,
                "image_path": resolved_path,
                "hash": image_hash,
            }
        )

    with _cache_lock:
        _cached_signature = signature
        _cached_records = list(records)

    return records, ""


def get_reference_dataset_status() -> dict[str, Any]:
    enabled = _is_enabled(os.getenv("REFERENCE_DATASET_ENABLED", "1"), default=True)
    mode = _reference_mode()

    if mode == "web":
        return {
            "enabled": enabled,
            "mode": "web",
            "dataset_path": "web-search",
            "dataset_exists": True,
            "record_count": 1,
            "note": "Using live web references and datasets.",
        }

    path = _dataset_path()

    if not enabled:
        return {
            "enabled": False,
            "mode": "local",
            "dataset_path": str(path),
            "dataset_exists": path.exists(),
            "record_count": 0,
            "note": "Disabled by REFERENCE_DATASET_ENABLED.",
        }

    records, note = _load_dataset_records()
    return {
        "enabled": True,
        "mode": "local",
        "dataset_path": str(path),
        "dataset_exists": path.exists(),
        "record_count": len(records),
        "note": note,
    }


def compare_against_reference_dataset(
    image: Image.Image,
    caption_analysis: dict[str, Any],
    claimed_date: str | None,
    claimed_location: str | None,
    image_analysis: dict[str, Any],
) -> dict[str, Any]:
    enabled = _is_enabled(os.getenv("REFERENCE_DATASET_ENABLED", "1"), default=True)
    if not enabled:
        payload = dict(DEFAULT_REFERENCE_COMPARISON)
        payload["enabled"] = False
        payload["note"] = "Reference dataset comparison disabled by REFERENCE_DATASET_ENABLED."
        return payload

    if _reference_mode() == "web":
        return _compare_against_web_references(
            caption_analysis=caption_analysis,
            claimed_date=claimed_date,
            claimed_location=claimed_location,
            image_analysis=image_analysis,
        )

    records, dataset_note = _load_dataset_records()
    if not records:
        payload = dict(DEFAULT_REFERENCE_COMPARISON)
        payload["enabled"] = True
        payload["note"] = dataset_note or "Reference dataset is empty."
        return payload

    query_hash = _dhash(image.convert("RGB"))

    claimed_event = str(caption_analysis.get("claimed_event") or "").strip()
    if not claimed_event or claimed_event.lower() == "unknown":
        claimed_event = str(image_analysis.get("event_type") or "").strip()

    location_hint = _clean_optional_claim(claimed_location)
    claimed_year = _extract_year(_clean_optional_claim(claimed_date))

    strict_threshold = float(os.getenv("REFERENCE_MATCH_THRESHOLD", "0.86") or 0.86)
    candidate_threshold = float(os.getenv("REFERENCE_CANDIDATE_THRESHOLD", "0.70") or 0.70)
    context_threshold = float(os.getenv("REFERENCE_CONTEXT_THRESHOLD", "0.55") or 0.55)

    candidates: list[dict[str, Any]] = []
    for record in records:
        record_hash = record.get("hash")
        image_similarity = _hamming_similarity(query_hash, record_hash) if isinstance(record_hash, np.ndarray) else 0.0

        event_similarity = _jaccard_similarity(claimed_event, str(record.get("event", "")))
        location_similarity = _jaccard_similarity(location_hint, str(record.get("location", "")))
        context_similarity = (event_similarity * 0.6) + (location_similarity * 0.4)
        combined_similarity = (image_similarity * 0.8) + (context_similarity * 0.2)

        if image_similarity < candidate_threshold and combined_similarity < candidate_threshold:
            continue

        candidates.append(
            {
                "id": record["id"],
                "title": record["title"],
                "source": record["source"],
                "date": record["date"],
                "event": record["event"],
                "location": record["location"],
                "image_similarity": round(image_similarity, 3),
                "context_similarity": round(context_similarity, 3),
                "combined_similarity": round(combined_similarity, 3),
                "event_similarity": round(event_similarity, 3),
                "location_similarity": round(location_similarity, 3),
            }
        )

    candidates.sort(key=lambda item: item["combined_similarity"], reverse=True)

    matched = False
    best_match = candidates[0] if candidates else None
    if best_match:
        matched = bool(
            best_match["image_similarity"] >= strict_threshold
            or (
                best_match["image_similarity"] >= (strict_threshold - 0.08)
                and best_match["context_similarity"] >= context_threshold
            )
        )

    date_penalty = 0
    location_penalty = 0
    event_penalty = 0

    if matched and best_match:
        reference_year = _extract_year(best_match.get("date"))
        if claimed_year is not None and reference_year is not None:
            if reference_year <= claimed_year - 2:
                date_penalty = 22
            elif reference_year < claimed_year:
                date_penalty = 12

        if location_hint and best_match.get("location"):
            similarity = float(best_match.get("location_similarity", 0.0))
            if similarity < 0.2:
                location_penalty = 16
            elif similarity < 0.45:
                location_penalty = 8

        if claimed_event and best_match.get("event"):
            similarity = float(best_match.get("event_similarity", 0.0))
            if similarity < 0.2:
                event_penalty = 14
            elif similarity < 0.45:
                event_penalty = 7

    total_penalty = date_penalty + location_penalty + event_penalty

    reuse_risk = "low"
    if matched and total_penalty >= 24:
        reuse_risk = "high"
    elif matched and total_penalty >= 10:
        reuse_risk = "medium"

    if not matched:
        note = "No strong known-reference match found in local dataset."
    elif total_penalty > 0:
        note = "Known reference match found with conflicting context signals."
    else:
        note = "Known reference match found with context that appears consistent."

    payload = {
        "enabled": True,
        "matched": matched,
        "reuse_risk": reuse_risk,
        "match_count": len(candidates),
        "best_match": best_match,
        "matches": candidates[:3],
        "date_mismatch_penalty": date_penalty,
        "location_mismatch_penalty": location_penalty,
        "event_mismatch_penalty": event_penalty,
        "note": note if not dataset_note else f"{note} {dataset_note}".strip(),
    }

    return payload
