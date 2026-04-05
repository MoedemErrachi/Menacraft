import asyncio
import html
import os
import re
import time
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import urlparse

import requests


DEFAULT_REVERSE_SEARCH = {
    "found_online": False,
    "earliest_appearance": "Unknown",
    "original_sources": [],
    "date_mismatch_penalty": 0,
    "location_mismatch_penalty": 0,
    "note": "Reverse search unavailable.",
}

_search_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}


def _search_cache_ttl_seconds() -> float:
    raw = os.getenv("REVERSE_SEARCH_CACHE_TTL_SECONDS", "180").strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 180.0


def _get_cached_search_items(query: str, max_results: int) -> list[dict[str, Any]] | None:
    ttl = _search_cache_ttl_seconds()
    if ttl <= 0:
        return None

    key = query.strip().lower()
    now = time.time()
    entry = _search_cache.get(key)
    if not entry:
        return None

    expires_at, items = entry
    if expires_at < now:
        _search_cache.pop(key, None)
        return None

    return [dict(item) for item in items[:max_results]]


def _set_cached_search_items(query: str, items: list[dict[str, Any]]) -> None:
    ttl = _search_cache_ttl_seconds()
    if ttl <= 0:
        return

    key = query.strip().lower()
    _search_cache[key] = (time.time() + ttl, [dict(item) for item in items[:12]])


def _search_google_news_rss_items(query: str, max_results: int = 8) -> list[dict[str, Any]]:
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
    items: list[dict[str, Any]] = []
    for node in root.findall(".//item"):
        title = str(node.findtext("title") or "").strip() or "Unknown title"
        link = str(node.findtext("link") or "").strip()
        pub_date = str(node.findtext("pubDate") or "").strip()
        description_html = str(node.findtext("description") or "").strip()
        description = html.unescape(re.sub(r"<[^>]+>", " ", description_html)).strip()
        snippet = " | ".join([part for part in [pub_date, description] if part])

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
                "displayLink": display_link,
            }
        )

        if len(items) >= max_results:
            break

    return items


def _is_enabled(value: str, default: bool = False) -> bool:
    normalized = value.strip().lower()
    if not normalized:
        return default
    return normalized in {"1", "true", "yes", "on"}


def get_reverse_search_status() -> dict[str, Any]:
    api_key = os.getenv("GOOGLE_SEARCH_API_KEY", "").strip()
    engine_id = os.getenv("GOOGLE_SEARCH_ENGINE_ID", "").strip()
    return {
        "enabled": _is_enabled(os.getenv("REVERSE_SEARCH_ENABLED", "1"), default=True),
        "api_key_configured": bool(api_key),
        "engine_id_configured": bool(engine_id),
        "allow_public_upload": _is_enabled(os.getenv("REVERSE_SEARCH_ALLOW_PUBLIC_UPLOAD", "0"), default=False),
        "provider": "duckduckgo-web",
        "requires_credentials": False,
    }


def _extract_years(text: str) -> list[int]:
    if not text:
        return []
    return [int(match) for match in re.findall(r"(?:19|20)\d{2}", text)]


def _extract_claimed_year(claimed_date: str | None) -> int | None:
    if not claimed_date:
        return None
    years = _extract_years(claimed_date)
    return years[0] if years else None


def _run_search_sync(query: str, max_results: int = 8) -> dict[str, Any]:
    cached = _get_cached_search_items(query, max_results=max_results)
    if cached is not None:
        return {"items": cached}

    # Web search provider without API keys.
    items: list[dict[str, Any]] = []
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

        if not ddg_challenge:
            result_blocks = re.split(r'<div class="result results_links[^\"]*">', body)

            for block in result_blocks[1:]:
                title_match = re.search(r'<a[^>]*class="result__a"[^>]*>(.*?)</a>', block, flags=re.S)
                href_match = re.search(r'<a[^>]*class="result__a"[^>]*href="([^"]+)"', block)
                snippet_match = re.search(
                    r'<(?:a|div)[^>]*class="result__snippet"[^>]*>(.*?)</(?:a|div)>',
                    block,
                    flags=re.S,
                )

                title_html = title_match.group(1) if title_match else ""
                href = href_match.group(1).strip() if href_match else ""
                snippet_html = snippet_match.group(1) if snippet_match else ""

                title = html.unescape(re.sub(r"<[^>]+>", " ", title_html)).strip()
                snippet = html.unescape(re.sub(r"<[^>]+>", " ", snippet_html)).strip()

                if href.startswith("//"):
                    href = f"https:{href}"

                if href.startswith("/") and "uddg=" in href:
                    uddg_match = re.search(r"[?&]uddg=([^&]+)", href)
                    if uddg_match:
                        href = requests.utils.unquote(uddg_match.group(1))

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
                        "displayLink": display_link,
                    }
                )

                if len(items) >= max_results:
                    break
    except requests.RequestException:
        items = []

    if items:
        _set_cached_search_items(query, items)
        return {"items": items}

    gdelt_items: list[dict[str, Any]] = []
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

        # When GDELT is rate-limited, continue to next provider.
        if gdelt_response.status_code != 429:
            gdelt_response.raise_for_status()
            gdelt_payload = gdelt_response.json()
            articles = gdelt_payload.get("articles", []) if isinstance(gdelt_payload, dict) else []
            if not isinstance(articles, list):
                articles = []

            for article in articles[:max_results]:
                if not isinstance(article, dict):
                    continue

                title = str(article.get("title", "")).strip()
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

                gdelt_items.append(
                    {
                        "title": title or "Unknown title",
                        "snippet": snippet,
                        "link": link,
                        "displayLink": display_link,
                    }
                )
    except requests.RequestException:
        gdelt_items = []

    if gdelt_items:
        _set_cached_search_items(query, gdelt_items)
        return {"items": gdelt_items[:max_results]}

    try:
        rss_items = _search_google_news_rss_items(query, max_results=max_results)
    except Exception:
        rss_items = []

    if rss_items:
        _set_cached_search_items(query, rss_items)
        return {"items": rss_items[:max_results]}

    return {"items": []}


def _safe_error_message(exc: Exception) -> str:
    if isinstance(exc, requests.HTTPError):
        response = exc.response
        if response is not None:
            status = response.status_code
            message = "HTTP error"
            try:
                payload = response.json()
                if isinstance(payload, dict):
                    error_block = payload.get("error", {})
                    extracted = str(error_block.get("message", "")).strip()
                    if extracted:
                        message = extracted
            except Exception:
                reason = str(getattr(response, "reason", "")).strip()
                if reason:
                    message = reason

            return f"Reverse search unavailable: HTTP {status} ({message})"

    return "Reverse search unavailable: request failed."


def _upload_temp_image_sync(image_bytes: bytes) -> str | None:
    upload_url = os.getenv("REVERSE_SEARCH_UPLOAD_URL", "https://0x0.st").strip()
    if not upload_url:
        return None

    try:
        response = requests.post(
            upload_url,
            files={"file": ("context-image.jpg", image_bytes, "image/jpeg")},
            timeout=20,
        )
        response.raise_for_status()
        url = response.text.strip()
        if url.startswith("http"):
            return url
    except Exception:
        return None

    return None


def _build_query(caption: str, image_analysis: dict[str, Any], public_image_url: str | None) -> str:
    _ = public_image_url
    caption_part = " ".join(caption.split()[:10]).strip()
    claimed_location = str(image_analysis.get("_claimed_location", "")).strip()
    claimed_date = str(image_analysis.get("_claimed_date", "")).strip()
    claimed_year = _extract_claimed_year(claimed_date)
    event_part = str(image_analysis.get("event_type", "")).strip()

    date_part = str(claimed_year) if claimed_year is not None else " ".join(claimed_date.split()[:2]).strip()

    ordered_parts = [caption_part, claimed_location, date_part, event_part, "news"]
    query_parts: list[str] = []
    seen: set[str] = set()

    for part in ordered_parts:
        cleaned = part.strip()
        if not cleaned or cleaned.lower() == "unknown":
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        query_parts.append(cleaned)

    return " ".join(query_parts)[:220] or "news event verification"


def _location_in_text(claimed_location: str, text: str) -> bool:
    normalized_claim = re.sub(r"[^a-z0-9\s]", " ", claimed_location.lower())
    normalized_text = re.sub(r"[^a-z0-9\s]", " ", text.lower())

    if not normalized_claim.strip():
        return False

    if normalized_claim.strip() in normalized_text:
        return True

    claim_tokens = [token for token in normalized_claim.split() if len(token) >= 4]
    if not claim_tokens:
        claim_tokens = [token for token in normalized_claim.split() if token]

    if not claim_tokens:
        return False

    matched = sum(1 for token in claim_tokens if token in normalized_text)
    return matched >= max(1, len(claim_tokens) // 2)


def _classify_result_signal(
    title: str,
    snippet: str,
    caption: str,
    event_type: str,
    claimed_location: str | None,
) -> str:
    text = f"{title} {snippet}".lower()
    contradiction_markers = {
        "false",
        "fake",
        "hoax",
        "misleading",
        "debunk",
        "not in",
        "old photo",
        "unrelated",
        "fact check",
    }

    if any(marker in text for marker in contradiction_markers):
        return "contradict"

    support_score = 0

    caption_tokens = [token for token in re.findall(r"[A-Za-z0-9]+", caption.lower()) if len(token) > 3][:6]
    for token in caption_tokens:
        if token in text:
            support_score += 1

    normalized_event = event_type.strip().lower()
    if normalized_event and normalized_event != "unknown" and normalized_event in text:
        support_score += 2

    if claimed_location and _location_in_text(claimed_location, text):
        support_score += 1

    if support_score >= 2:
        return "support"

    return "neutral"


def _compute_location_penalty(
    claimed_location: str | None,
    detected_location_clues: str,
    search_items: list[dict[str, Any]],
) -> int:
    if not claimed_location:
        return 0

    normalized_claim = claimed_location.strip().lower()
    if not normalized_claim:
        return 0

    has_match = any(
        _location_in_text(
            normalized_claim,
            f"{str(item.get('title', ''))} {str(item.get('snippet', ''))}",
        )
        for item in search_items[:8]
    )

    if has_match:
        return 0

    if detected_location_clues and normalized_claim not in detected_location_clues.lower():
        return 20

    return 12


async def reverse_search_origin(
    image_bytes: bytes,
    caption: str,
    claimed_date: str | None,
    claimed_location: str | None,
    image_analysis: dict[str, Any],
) -> dict[str, Any]:
    query_context = dict(image_analysis)
    query_context["_claimed_location"] = claimed_location or ""
    query_context["_claimed_date"] = claimed_date or ""
    query = _build_query(caption, query_context, None)

    status = get_reverse_search_status()
    if not status["enabled"]:
        fallback = dict(DEFAULT_REVERSE_SEARCH)
        fallback["note"] = "Reverse search is disabled by REVERSE_SEARCH_ENABLED."
        fallback["search_query_used"] = query
        return fallback

    public_image_url: str | None = None
    if status["allow_public_upload"]:
        public_image_url = await asyncio.to_thread(_upload_temp_image_sync, image_bytes)

    query = _build_query(caption, query_context, public_image_url)

    try:
        payload = await asyncio.to_thread(_run_search_sync, query)
    except Exception as exc:
        fallback = dict(DEFAULT_REVERSE_SEARCH)
        fallback["note"] = _safe_error_message(exc)
        fallback["search_query_used"] = query
        return fallback

    items = payload.get("items", []) if isinstance(payload, dict) else []
    if not isinstance(items, list):
        items = []

    years_found: list[int] = []
    sources: list[dict[str, str]] = []
    support_hits = 0
    contradict_hits = 0
    location_mentions = 0
    event_type = str(image_analysis.get("event_type", "")).strip()

    for item in items[:8]:
        title = str(item.get("title", ""))
        snippet = str(item.get("snippet", ""))
        link = str(item.get("link", ""))
        display_link = str(item.get("displayLink", ""))

        text_blob = f"{title} {snippet}"
        candidate_years = _extract_years(text_blob)
        years_found.extend(candidate_years)

        signal = _classify_result_signal(
            title=title,
            snippet=snippet,
            caption=caption,
            event_type=event_type,
            claimed_location=claimed_location,
        )
        if signal == "support":
            support_hits += 1
        elif signal == "contradict":
            contradict_hits += 1

        if claimed_location and _location_in_text(claimed_location, text_blob):
            location_mentions += 1

        source_date = str(min(candidate_years)) if candidate_years else "Unknown"
        if link:
            sources.append(
                {
                    "name": display_link or title[:60] or "Unknown source",
                    "url": link,
                    "date": source_date,
                }
            )

    earliest_year = min(years_found) if years_found else None
    claimed_year = _extract_claimed_year(claimed_date)

    date_penalty = 0
    if earliest_year is not None and claimed_year is not None:
        if earliest_year <= claimed_year - 2:
            date_penalty = 30
        elif earliest_year < claimed_year:
            date_penalty = 15

    location_penalty = _compute_location_penalty(
        claimed_location=claimed_location,
        detected_location_clues=str(image_analysis.get("detected_location_clues", "")),
        search_items=items,
    )

    if contradict_hits > support_hits and contradict_hits > 0:
        note = "Web search found signals that may contradict the caption context."
    elif support_hits > 0:
        note = "Web search found context that may support the caption."
    elif items:
        note = "Web search returned results, but the context signals are inconclusive."
    else:
        note = "Web search found no relevant results."

    if claimed_location and items and location_mentions == 0:
        note = f"{note} Claimed location is not clearly mentioned in top results."

    return {
        "found_online": bool(items),
        "earliest_appearance": str(earliest_year) if earliest_year is not None else "Unknown",
        "original_sources": sources[:3],
        "date_mismatch_penalty": date_penalty,
        "location_mismatch_penalty": location_penalty,
        "note": note,
        "search_query_used": query,
    }
