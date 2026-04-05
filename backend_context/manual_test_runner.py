from __future__ import annotations

import argparse
import json
import mimetypes
from pathlib import Path
from typing import Any

import requests

# ----------------------------
# EDIT THIS SECTION ONLY
# ----------------------------
API_BASE_URL = "http://127.0.0.1:8000"
REQUEST_TIMEOUT_SECONDS = 180
ACTIVE_CASE = "edit_me"
SAVE_RESPONSE_TO_FILE = True

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_FILE = Path(__file__).resolve().parent / "last_test_response.json"

TEST_CASES: dict[str, dict[str, Any]] = {
    "edit_me": {
        "image_path": str(PROJECT_ROOT / "test2.jpg"),
        "caption": "this is an image of another plant green. ",
        "claimed_date": "2026-04-04",
        "claimed_location": "Paris, France",
    },
    "no_location_case": {
        "image_path": str(PROJECT_ROOT / "test2.jpg"),
        "caption": "This image shows a flood that happened this week.",
        "claimed_date": "2026-04-04",
        "claimed_location": "",
    },
}


# ----------------------------
# INTERNAL LOGIC
# ----------------------------
def _healthcheck(api_base_url: str) -> bool:
    url = f"{api_base_url.rstrip('/')}/health"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        return data.get("status") == "ok"
    except requests.RequestException:
        return False


def _guess_mime_type(image_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(str(image_path))
    if mime_type in {"image/jpeg", "image/png", "image/webp"}:
        return mime_type
    return "image/jpeg"


def _build_form_data(case: dict[str, Any]) -> tuple[dict[str, str], Path]:
    image_path = Path(str(case.get("image_path", "")).strip())
    if not image_path.is_absolute():
        image_path = (PROJECT_ROOT / image_path).resolve()

    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    caption = str(case.get("caption", "")).strip()
    if not caption:
        raise ValueError("caption is required in the selected test case")

    data = {"caption": caption}

    claimed_date = str(case.get("claimed_date", "")).strip()
    if claimed_date:
        data["claimed_date"] = claimed_date

    claimed_location = str(case.get("claimed_location", "")).strip()
    if claimed_location:
        data["claimed_location"] = claimed_location

    return data, image_path


def _print_summary(payload: dict[str, Any]) -> None:
    print("\n--- Result Summary ---")
    print(f"Verdict: {payload.get('verdict', 'Unknown')}")
    print(f"Score: {payload.get('consistency_score', 'Unknown')}")
    print(f"Confidence: {payload.get('confidence_level', 'Unknown')}")

    explanation = str(payload.get("explanation", "")).strip()
    if explanation:
        print(f"Explanation: {explanation}")

    contradictions = payload.get("comparison", {}).get("contradictions", [])
    if isinstance(contradictions, list) and contradictions:
        print("Contradictions:")
        for item in contradictions:
            print(f"- {item}")

    reverse = payload.get("reverse_search", {})
    if isinstance(reverse, dict):
        note = str(reverse.get("note", "")).strip()
        if note:
            print(f"Reverse search note: {note}")

    reference = payload.get("reference_comparison", {})
    if isinstance(reference, dict) and reference:
        print(
            "Reference comparison: "
            f"enabled={reference.get('enabled', False)}, "
            f"matched={reference.get('matched', False)}, "
            f"reuse_risk={reference.get('reuse_risk', 'low')}"
        )
        ref_note = str(reference.get("note", "")).strip()
        if ref_note:
            print(f"Reference note: {ref_note}")


def run_test_case(case_name: str, api_base_url: str, timeout_seconds: int, skip_healthcheck: bool = False) -> int:
    if case_name not in TEST_CASES:
        print(f"Unknown case '{case_name}'. Available cases: {', '.join(TEST_CASES.keys())}")
        return 1

    if not skip_healthcheck and not _healthcheck(api_base_url):
        print("Backend is not reachable on /health.")
        print("Start it first with:")
        print("python -m uvicorn main:app --app-dir .\\project\\backend --host 127.0.0.1 --port 8000")
        return 1

    case = TEST_CASES[case_name]
    try:
        data, image_path = _build_form_data(case)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Invalid test case '{case_name}': {exc}")
        return 1

    url = f"{api_base_url.rstrip('/')}/analyze"
    mime_type = _guess_mime_type(image_path)

    try:
        with image_path.open("rb") as image_file:
            files = {
                "image": (image_path.name, image_file, mime_type),
            }
            response = requests.post(
                url,
                files=files,
                data=data,
                timeout=timeout_seconds,
            )
        response.raise_for_status()
    except requests.RequestException as exc:
        print(f"Request failed: {exc}")
        return 1

    try:
        payload = response.json()
    except json.JSONDecodeError:
        print("Server did not return valid JSON.")
        print(response.text)
        return 1

    print("\n--- Full JSON Response ---")
    print(json.dumps(payload, indent=2, ensure_ascii=True))
    _print_summary(payload)

    if SAVE_RESPONSE_TO_FILE:
        OUTPUT_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
        print(f"\nSaved response to: {OUTPUT_FILE}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Manual backend test runner for /analyze endpoint")
    parser.add_argument("--case", default=ACTIVE_CASE, help="Name of test case in TEST_CASES")
    parser.add_argument("--api", default=API_BASE_URL, help="Base API URL, e.g. http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=int, default=REQUEST_TIMEOUT_SECONDS, help="Request timeout in seconds")
    parser.add_argument("--skip-healthcheck", action="store_true", help="Skip GET /health before test")
    parser.add_argument("--list-cases", action="store_true", help="List available test case names")
    args = parser.parse_args()

    if args.list_cases:
        print("Available test cases:")
        for name in TEST_CASES:
            print(f"- {name}")
        return 0

    return run_test_case(
        case_name=args.case,
        api_base_url=args.api,
        timeout_seconds=args.timeout,
        skip_healthcheck=args.skip_healthcheck,
    )


if __name__ == "__main__":
    raise SystemExit(main())
