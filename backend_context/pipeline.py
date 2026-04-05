import asyncio
import copy
import hashlib
import logging
import os
import threading
import time
from typing import Any

from modules.clip_similarity import compute_clip_similarity
from modules.comparator import DEFAULT_COMPARISON, compare_context
from modules.explainer import generate_explanation, generate_explanation_fast
from modules.image_analyzer import DEFAULT_IMAGE_ANALYSIS, analyze_image_with_gemini
from modules.reference_dataset import DEFAULT_REFERENCE_COMPARISON, compare_against_reference_dataset
from modules.reverse_search import DEFAULT_REVERSE_SEARCH, reverse_search_origin
from modules.text_analyzer import DEFAULT_TEXT_ANALYSIS, extract_caption_claims

logger = logging.getLogger("context-verifier.pipeline")

_cache_lock = threading.Lock()
_pipeline_cache: dict[str, tuple[float, dict[str, Any]]] = {}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default

    try:
        value = float(raw)
    except ValueError:
        return default

    return max(minimum, value)


def _cache_ttl_seconds() -> float:
    return _env_float("CONTEXT_PIPELINE_CACHE_TTL_SECONDS", 120.0, minimum=0.0)


def _build_cache_key(
    image_bytes: bytes,
    caption: str,
    claimed_date: str | None,
    claimed_location: str | None,
    mode_signature: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(image_bytes)
    digest.update(b"\x1f")
    digest.update(caption.encode("utf-8", errors="ignore"))
    digest.update(b"\x1f")
    digest.update((claimed_date or "").encode("utf-8", errors="ignore"))
    digest.update(b"\x1f")
    digest.update((claimed_location or "").encode("utf-8", errors="ignore"))
    digest.update(b"\x1f")
    digest.update(mode_signature.encode("utf-8", errors="ignore"))
    return digest.hexdigest()


def _get_cached_response(cache_key: str) -> dict[str, Any] | None:
    ttl = _cache_ttl_seconds()
    if ttl <= 0:
        return None

    now = time.time()
    with _cache_lock:
        entry = _pipeline_cache.get(cache_key)
        if not entry:
            return None

        expires_at, payload = entry
        if expires_at < now:
            _pipeline_cache.pop(cache_key, None)
            return None

        return copy.deepcopy(payload)


def _set_cached_response(cache_key: str, payload: dict[str, Any]) -> None:
    ttl = _cache_ttl_seconds()
    if ttl <= 0:
        return

    with _cache_lock:
        _pipeline_cache[cache_key] = (time.time() + ttl, copy.deepcopy(payload))


async def _run_stage(
    name: str,
    operation,
    timeout_seconds: float,
) -> tuple[str, Any | None, Exception | None, float]:
    started_at = time.perf_counter()
    try:
        if timeout_seconds > 0:
            result = await asyncio.wait_for(operation, timeout=timeout_seconds)
        else:
            result = await operation
        return name, result, None, time.perf_counter() - started_at
    except Exception as exc:
        return name, None, exc, time.perf_counter() - started_at


def _log_stage_error(stage_name: str, stage_error: Exception | None, timeout_seconds: float) -> None:
    if stage_error is None:
        return

    if isinstance(stage_error, asyncio.TimeoutError):
        if timeout_seconds > 0:
            logger.warning("%s timed out after %.2fs", stage_name, timeout_seconds)
        else:
            logger.warning("%s timed out.", stage_name)
        return

    logger.exception("%s failed", stage_name, exc_info=stage_error)


def _clamp(value: float, minimum: float = 0.0, maximum: float = 100.0) -> float:
    return max(minimum, min(maximum, value))


def _score_to_verdict(score: int) -> str:
    if score >= 75:
        return "CONSISTENT"
    if score >= 40:
        return "LIKELY MISLEADING"
    return "INCONSISTENT"


def _confidence_level(score: int, failed_modules: list[str]) -> str:
    if len(failed_modules) >= 2:
        return "Low"
    if len(failed_modules) == 1:
        return "Medium"
    if 40 <= score <= 74:
        return "Medium"
    if score >= 85 or score <= 20:
        return "High"
    return "Medium"


def _weighted_average(components: list[tuple[float, float]]) -> float:
    if not components:
        return 50.0

    total_weight = sum(weight for _, weight in components)
    if total_weight <= 0:
        return 50.0

    return sum(value * weight for value, weight in components) / total_weight


def _is_uncertain_explanation(explanation: str) -> bool:
    lowered = explanation.strip().lower()
    uncertainty_markers = (
        "insufficient evidence",
        "uncertain",
        "unable",
        "cannot determine",
        "cannot be verified",
        "cannot be confirmed",
        "cannot verify",
        "cannot confirm",
        "not enough information",
        "unknown",
    )
    return any(marker in lowered for marker in uncertainty_markers)


def _comparison_penalty(
    comparison: dict[str, Any],
    llm_score: int,
    failed_modules: set[str],
) -> float:
    # If comparator failed, defaults can look like mismatches even when they are not real findings.
    if "comparator" in failed_modules:
        return 0.0

    penalty = 0.0

    mismatch_weights = {
        "event_match": 9.0,
        "location_match": 6.0,
        "time_match": 7.0,
    }
    uncertain_weights = {
        "event_match": 3.0,
        "location_match": 2.0,
        "time_match": 3.0,
    }

    for key, strong_weight in mismatch_weights.items():
        block = comparison.get(key, {})
        if not isinstance(block, dict):
            continue

        match_value = block.get("match")
        if match_value is True:
            continue

        explanation = str(block.get("explanation", ""))
        if _is_uncertain_explanation(explanation):
            penalty += uncertain_weights.get(key, 3.0)
        else:
            penalty += strong_weight

    contradictions = comparison.get("contradictions", [])
    if isinstance(contradictions, list):
        contradiction_penalty = 0.0
        for item in contradictions:
            text = str(item).strip()
            if not text:
                continue
            if _is_uncertain_explanation(text):
                contradiction_penalty += 1.5
            else:
                contradiction_penalty += 6.0
        penalty += min(20.0, contradiction_penalty)

    # Very low LLM consistency should amplify the downward correction.
    if llm_score < 25:
        penalty += 6.0
    elif llm_score < 40:
        penalty += 4.0

    return min(34.0, penalty)


async def run_pipeline(
    image_bytes: bytes,
    image,
    caption: str,
    claimed_date: str | None = None,
    claimed_location: str | None = None,
) -> dict[str, Any]:
    started_at = time.perf_counter()

    fast_mode = _env_bool("CONTEXT_FAST_MODE", default=True)
    disable_reverse_search = _env_bool("CONTEXT_DISABLE_REVERSE_SEARCH", default=fast_mode)
    disable_reference_dataset = _env_bool("CONTEXT_DISABLE_REFERENCE_DATASET", default=fast_mode)
    use_llm_explanation = _env_bool("CONTEXT_USE_LLM_EXPLANATION", default=not fast_mode)

    image_timeout = _env_float("CONTEXT_TIMEOUT_IMAGE_SECONDS", 14.0 if fast_mode else 20.0)
    text_timeout = _env_float("CONTEXT_TIMEOUT_TEXT_SECONDS", 6.0 if fast_mode else 12.0)
    comparator_timeout = _env_float("CONTEXT_TIMEOUT_COMPARATOR_SECONDS", 10.0 if fast_mode else 16.0)
    clip_timeout = _env_float("CONTEXT_TIMEOUT_CLIP_SECONDS", 6.0 if fast_mode else 10.0)
    reverse_timeout = _env_float("CONTEXT_TIMEOUT_REVERSE_SECONDS", 5.0 if fast_mode else 12.0)
    reference_timeout = _env_float("CONTEXT_TIMEOUT_REFERENCE_SECONDS", 5.0 if fast_mode else 12.0)
    explanation_timeout = _env_float("CONTEXT_TIMEOUT_EXPLANATION_SECONDS", 6.0)

    mode_signature = "|".join(
        [
            f"fast={int(fast_mode)}",
            f"disable_reverse={int(disable_reverse_search)}",
            f"disable_reference={int(disable_reference_dataset)}",
            f"llm_explanation={int(use_llm_explanation)}",
            f"text_mode={(os.getenv('TEXT_ANALYZER_MODE', 'fast') or 'fast').strip().lower()}",
        ]
    )

    cache_key = _build_cache_key(
        image_bytes=image_bytes,
        caption=caption,
        claimed_date=claimed_date,
        claimed_location=claimed_location,
        mode_signature=mode_signature,
    )
    cached = _get_cached_response(cache_key)
    if cached is not None:
        performance = cached.get("performance")
        if not isinstance(performance, dict):
            performance = {}
            cached["performance"] = performance
        performance["cache_hit"] = True
        performance["fast_mode"] = fast_mode
        cached["processing_time_seconds"] = round(time.perf_counter() - started_at, 2)
        return cached

    failed_modules: list[str] = []
    disabled_modules: list[str] = []
    stage_timings_ms: dict[str, float] = {}

    image_analysis: dict[str, Any] = dict(DEFAULT_IMAGE_ANALYSIS)
    caption_analysis: dict[str, Any] = dict(DEFAULT_TEXT_ANALYSIS)

    initial_stage_results = await asyncio.gather(
        _run_stage("image_analyzer", analyze_image_with_gemini(image_bytes), image_timeout),
        _run_stage("text_analyzer", extract_caption_claims(caption), text_timeout),
    )

    for stage_name, stage_result, stage_error, stage_elapsed in initial_stage_results:
        stage_timings_ms[stage_name] = round(stage_elapsed * 1000, 1)
        if stage_error is not None:
            failed_modules.append(stage_name)
            _log_stage_error(stage_name, stage_error, image_timeout if stage_name == "image_analyzer" else text_timeout)
            continue

        if stage_name == "image_analyzer":
            image_analysis = stage_result
        elif stage_name == "text_analyzer":
            caption_analysis = stage_result

    comparison: dict[str, Any] = dict(DEFAULT_COMPARISON)
    clip_data: dict[str, Any] = {"raw_similarity": 0.5, "normalized_score": 50.0, "model": "unavailable"}
    reverse_data: dict[str, Any] = dict(DEFAULT_REVERSE_SEARCH)
    reference_data: dict[str, Any] = dict(DEFAULT_REFERENCE_COMPARISON)

    parallel_stage_specs: list[tuple[str, Any, float]] = [
        (
            "comparator",
            compare_context(
                image_analysis=image_analysis,
                caption_analysis=caption_analysis,
                claimed_date=claimed_date,
                claimed_location=claimed_location,
            ),
            comparator_timeout,
        ),
        ("clip_similarity", compute_clip_similarity(image=image, caption=caption), clip_timeout),
    ]

    if disable_reverse_search:
        disabled_modules.append("reverse_search")
        reverse_data["note"] = "Reverse search skipped to reduce latency."
    else:
        parallel_stage_specs.append(
            (
                "reverse_search",
                reverse_search_origin(
                    image_bytes=image_bytes,
                    caption=caption,
                    claimed_date=claimed_date,
                    claimed_location=claimed_location,
                    image_analysis=image_analysis,
                ),
                reverse_timeout,
            )
        )

    if disable_reference_dataset:
        disabled_modules.append("reference_dataset")
        reference_data["enabled"] = False
        reference_data["note"] = "Reference comparison skipped to reduce latency."
    else:
        parallel_stage_specs.append(
            (
                "reference_dataset",
                asyncio.to_thread(
                    compare_against_reference_dataset,
                    image,
                    caption_analysis,
                    claimed_date,
                    claimed_location,
                    image_analysis,
                ),
                reference_timeout,
            )
        )

    parallel_stage_results = await asyncio.gather(
        *[
            _run_stage(name=stage_name, operation=operation, timeout_seconds=timeout_seconds)
            for stage_name, operation, timeout_seconds in parallel_stage_specs
        ]
    )

    for stage_name, stage_result, stage_error, stage_elapsed in parallel_stage_results:
        stage_timings_ms[stage_name] = round(stage_elapsed * 1000, 1)
        timeout_map = {
            "comparator": comparator_timeout,
            "clip_similarity": clip_timeout,
            "reverse_search": reverse_timeout,
            "reference_dataset": reference_timeout,
        }

        if stage_error is not None:
            failed_modules.append(stage_name)
            _log_stage_error(stage_name, stage_error, timeout_map.get(stage_name, 0.0))
            continue

        if stage_name == "comparator":
            comparison = stage_result
        elif stage_name == "clip_similarity":
            clip_data = stage_result
        elif stage_name == "reverse_search":
            reverse_data = stage_result
        elif stage_name == "reference_dataset":
            reference_data = stage_result

    llm_score = int(comparison.get("llm_consistency_score", 50))
    clip_score_normalized = float(clip_data.get("normalized_score", 50.0))

    reverse_search_penalty = float(
        reverse_data.get("date_mismatch_penalty", 0) + reverse_data.get("location_mismatch_penalty", 0)
    )
    reverse_search_penalty = _clamp(reverse_search_penalty, 0.0, 50.0)
    reverse_signal_score = _clamp(100.0 - (reverse_search_penalty * 2.0), 0.0, 100.0)

    reference_penalty_total = float(
        reference_data.get("date_mismatch_penalty", 0)
        + reference_data.get("location_mismatch_penalty", 0)
        + reference_data.get("event_mismatch_penalty", 0)
    )
    reference_penalty_total = _clamp(reference_penalty_total, 0.0, 60.0)

    if reference_data.get("matched", False):
        reference_signal_score = _clamp(100.0 - (reference_penalty_total * 2.0), 0.0, 100.0)
    elif reference_data.get("enabled", False):
        reference_signal_score = 55.0
    else:
        reference_signal_score = 50.0

    failed_set = set(failed_modules)
    disabled_set = set(disabled_modules)
    inactive_modules = failed_set.union(disabled_set)
    score_components: list[tuple[float, float]] = []

    if "comparator" not in inactive_modules:
        score_components.append((llm_score, 0.5))
    else:
        if "clip_similarity" not in inactive_modules:
            proxy_reverse_score = reverse_signal_score if "reverse_search" not in inactive_modules else 50.0
            proxy_llm = _clamp((clip_score_normalized * 0.7) + (proxy_reverse_score * 0.3), 0.0, 100.0)
            score_components.append((proxy_llm, 0.5))

    if "clip_similarity" not in inactive_modules:
        score_components.append((clip_score_normalized, 0.3))

    if "reverse_search" not in inactive_modules:
        score_components.append((reverse_signal_score, 0.2))

    if "reference_dataset" not in inactive_modules and reference_data.get("enabled", False):
        score_components.append((reference_signal_score, 0.15))

    if not score_components:
        score_components.append((50.0, 1.0))

    base_score = _weighted_average(score_components)
    penalty = _comparison_penalty(
        comparison=comparison,
        llm_score=llm_score,
        failed_modules=failed_set,
    )

    reference_penalty = 0.0
    if "reference_dataset" not in inactive_modules and reference_data.get("matched", False):
        reference_penalty = min(18.0, reference_penalty_total * 0.5)
        if str(reference_data.get("reuse_risk", "")).lower() == "high":
            reference_penalty += 4.0

    final_score = base_score - penalty - reference_penalty

    final_score = _clamp(final_score, 0.0, 100.0)
    consistency_score = int(round(final_score))
    verdict = _score_to_verdict(consistency_score)

    response_payload: dict[str, Any] = {
        "verdict": verdict,
        "consistency_score": consistency_score,
        "confidence_level": _confidence_level(consistency_score, failed_modules),
        "image_analysis": {
            "scene_description": str(image_analysis.get("scene_description", "Unknown")),
            "event_type": str(image_analysis.get("event_type", "Unknown")),
            "setting": str(image_analysis.get("setting", "Unknown")),
            "time_period_estimate": str(image_analysis.get("time_period_estimate", "Unknown")),
            "detected_location_clues": str(image_analysis.get("detected_location_clues", "Unknown")),
        },
        "caption_analysis": {
            "claimed_event": str(caption_analysis.get("claimed_event", "Unknown")),
            "claimed_location": str(
                claimed_location or caption_analysis.get("claimed_location", "Unknown")
            ),
            "claimed_date": str(claimed_date or caption_analysis.get("claimed_date", "Unknown")),
            "emotional_tone": str(caption_analysis.get("emotional_tone", "neutral")),
        },
        "comparison": {
            "event_match": comparison.get("event_match", DEFAULT_COMPARISON["event_match"]),
            "location_match": comparison.get("location_match", DEFAULT_COMPARISON["location_match"]),
            "time_match": comparison.get("time_match", DEFAULT_COMPARISON["time_match"]),
            "contradictions": comparison.get("contradictions", []),
        },
        "clip_similarity_score": round(float(clip_data.get("raw_similarity", 0.5)), 2),
        "reverse_search": {
            "found_online": bool(reverse_data.get("found_online", False)),
            "earliest_appearance": str(reverse_data.get("earliest_appearance", "Unknown")),
            "original_sources": reverse_data.get("original_sources", []),
            "note": str(reverse_data.get("note", "")),
        },
        "reference_comparison": {
            "enabled": bool(reference_data.get("enabled", False)),
            "matched": bool(reference_data.get("matched", False)),
            "reuse_risk": str(reference_data.get("reuse_risk", "low")),
            "match_count": int(reference_data.get("match_count", 0) or 0),
            "best_match": reference_data.get("best_match"),
            "matches": reference_data.get("matches", []),
            "note": str(reference_data.get("note", "")),
        },
        "explanation": "",
        "processing_time_seconds": round(time.perf_counter() - started_at, 2),
        "performance": {
            "cache_hit": False,
            "fast_mode": fast_mode,
            "disabled_modules": [],
            "failed_modules": [],
            "stage_timings_ms": {},
        },
    }

    if use_llm_explanation:
        stage_name, stage_result, stage_error, stage_elapsed = await _run_stage(
            name="explainer",
            operation=generate_explanation(response_payload),
            timeout_seconds=explanation_timeout,
        )
        stage_timings_ms[stage_name] = round(stage_elapsed * 1000, 1)
        if stage_error is None and isinstance(stage_result, str) and stage_result.strip():
            response_payload["explanation"] = stage_result.strip()
        else:
            _log_stage_error(stage_name, stage_error, explanation_timeout)
            response_payload["explanation"] = generate_explanation_fast(response_payload)
    else:
        disabled_modules.append("explainer")
        explain_started = time.perf_counter()
        response_payload["explanation"] = generate_explanation_fast(response_payload)
        stage_timings_ms["explainer"] = round((time.perf_counter() - explain_started) * 1000, 1)

    response_payload["performance"] = {
        "cache_hit": False,
        "fast_mode": fast_mode,
        "disabled_modules": sorted(set(disabled_modules)),
        "failed_modules": sorted(set(failed_modules)),
        "stage_timings_ms": stage_timings_ms,
    }
    response_payload["processing_time_seconds"] = round(time.perf_counter() - started_at, 2)

    _set_cached_response(cache_key, response_payload)

    return response_payload
