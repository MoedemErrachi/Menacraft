import asyncio
import logging
import time
from typing import Any

from modules.clip_similarity import compute_clip_similarity
from modules.comparator import DEFAULT_COMPARISON, compare_context
from modules.explainer import generate_explanation
from modules.image_analyzer import DEFAULT_IMAGE_ANALYSIS, analyze_image_with_gemini
from modules.reference_dataset import DEFAULT_REFERENCE_COMPARISON, compare_against_reference_dataset
from modules.reverse_search import DEFAULT_REVERSE_SEARCH, reverse_search_origin
from modules.text_analyzer import DEFAULT_TEXT_ANALYSIS, extract_caption_claims

logger = logging.getLogger("context-verifier.pipeline")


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
    failed_modules: list[str] = []

    image_analysis: dict[str, Any] = dict(DEFAULT_IMAGE_ANALYSIS)
    caption_analysis: dict[str, Any] = dict(DEFAULT_TEXT_ANALYSIS)

    initial_results = await asyncio.gather(
        analyze_image_with_gemini(image_bytes),
        extract_caption_claims(caption),
        return_exceptions=True,
    )

    if isinstance(initial_results[0], Exception):
        failed_modules.append("image_analyzer")
        logger.exception("image_analyzer failed", exc_info=initial_results[0])
    else:
        image_analysis = initial_results[0]

    if isinstance(initial_results[1], Exception):
        failed_modules.append("text_analyzer")
        logger.exception("text_analyzer failed", exc_info=initial_results[1])
    else:
        caption_analysis = initial_results[1]

    parallel_results = await asyncio.gather(
        compare_context(
            image_analysis=image_analysis,
            caption_analysis=caption_analysis,
            claimed_date=claimed_date,
            claimed_location=claimed_location,
        ),
        compute_clip_similarity(image=image, caption=caption),
        reverse_search_origin(
            image_bytes=image_bytes,
            caption=caption,
            claimed_date=claimed_date,
            claimed_location=claimed_location,
            image_analysis=image_analysis,
        ),
        asyncio.to_thread(
            compare_against_reference_dataset,
            image,
            caption_analysis,
            claimed_date,
            claimed_location,
            image_analysis,
        ),
        return_exceptions=True,
    )

    comparison: dict[str, Any] = dict(DEFAULT_COMPARISON)
    clip_data: dict[str, Any] = {"raw_similarity": 0.5, "normalized_score": 50.0, "model": "unavailable"}
    reverse_data: dict[str, Any] = dict(DEFAULT_REVERSE_SEARCH)
    reference_data: dict[str, Any] = dict(DEFAULT_REFERENCE_COMPARISON)

    if isinstance(parallel_results[0], Exception):
        failed_modules.append("comparator")
        logger.exception("comparator failed", exc_info=parallel_results[0])
    else:
        comparison = parallel_results[0]

    if isinstance(parallel_results[1], Exception):
        failed_modules.append("clip_similarity")
        logger.exception("clip_similarity failed", exc_info=parallel_results[1])
    else:
        clip_data = parallel_results[1]

    if isinstance(parallel_results[2], Exception):
        failed_modules.append("reverse_search")
        logger.exception("reverse_search failed", exc_info=parallel_results[2])
    else:
        reverse_data = parallel_results[2]

    if isinstance(parallel_results[3], Exception):
        failed_modules.append("reference_dataset")
        logger.exception("reference_dataset failed", exc_info=parallel_results[3])
    else:
        reference_data = parallel_results[3]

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
    score_components: list[tuple[float, float]] = []

    if "comparator" not in failed_set:
        score_components.append((llm_score, 0.5))
    else:
        if "clip_similarity" not in failed_set:
            proxy_llm = _clamp((clip_score_normalized * 0.7) + (reverse_signal_score * 0.3), 0.0, 100.0)
            score_components.append((proxy_llm, 0.5))

    if "clip_similarity" not in failed_set:
        score_components.append((clip_score_normalized, 0.3))

    if "reverse_search" not in failed_set:
        score_components.append((reverse_signal_score, 0.2))

    if "reference_dataset" not in failed_set and reference_data.get("enabled", False):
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
    if "reference_dataset" not in failed_set and reference_data.get("matched", False):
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
    }

    response_payload["explanation"] = await generate_explanation(response_payload)

    return response_payload
