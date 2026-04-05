import json
import os
from typing import Any

from modules.gemini_client import generate_json


def _fallback_explanation(analysis: dict[str, Any]) -> str:
    verdict = analysis.get("verdict", "Uncertain")
    score = analysis.get("consistency_score", 50)
    contradictions = analysis.get("comparison", {}).get("contradictions", [])

    if contradictions:
        top_issue = contradictions[0]
        return (
            f"Verdict: {verdict} with a consistency score of {score}. "
            f"The strongest evidence is: {top_issue}. "
            "Some signals may still be uncertain, so interpret this result with caution."
        )

    return (
        f"Verdict: {verdict} with a consistency score of {score}. "
        "The current signals are limited, so this assessment should be treated as provisional."
    )


def generate_explanation_fast(analysis: dict[str, Any]) -> str:
    return _fallback_explanation(analysis)


async def generate_explanation(analysis: dict[str, Any]) -> str:
    prompt = f"""
You are writing user-facing verification summaries.
Given the analysis payload, return ONLY a raw JSON object with no markdown or code fences.

Required JSON schema:
{{
  "explanation": "string"
}}

Constraints:
- Write 2 to 3 plain-English sentences.
- Clearly state the verdict.
- Mention the most important evidence.
- Avoid technical jargon.
- If score is between 40 and 74, acknowledge uncertainty.

Analysis payload:
{json.dumps(analysis, ensure_ascii=False)}
""".strip()

    try:
        timeout_seconds = float(os.getenv("EXPLAINER_TIMEOUT_SECONDS", "8") or 8)
        response = await generate_json(
            prompt=prompt,
            model="gemini-1.5-flash",
            timeout_seconds=timeout_seconds,
        )
        explanation = str(response.get("explanation", "")).strip()
        if explanation:
            return explanation
    except Exception:
        pass

    return _fallback_explanation(analysis)
