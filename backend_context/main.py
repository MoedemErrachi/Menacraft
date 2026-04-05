import asyncio
import logging
import os
import time
import uuid
from io import BytesIO
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps

from modules.clip_similarity import get_clip_status, warmup_clip_model
from modules.gemini_client import get_gemini_config_status
from modules.reference_dataset import get_reference_dataset_status
from modules.reverse_search import get_reverse_search_status
from pipeline import run_pipeline

load_dotenv()
load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("context-verifier.api")

app = FastAPI(title="Contextual Consistency Verification API", version="1.0.0")

origins = [
    origin.strip()
    for origin in os.getenv(
        "FRONTEND_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _is_truthy(value: str, default: bool = False) -> bool:
    normalized = value.strip().lower()
    if not normalized:
        return default
    return normalized in {"1", "true", "yes", "on"}


@app.middleware("http")
async def request_logger(request, call_next):
    request_id = uuid.uuid4().hex[:8]
    started = time.perf_counter()

    logger.info("[%s] Started %s %s", request_id, request.method, request.url.path)
    try:
        response = await call_next(request)
    except Exception:
        elapsed = time.perf_counter() - started
        logger.exception("[%s] Failed in %.2fs", request_id, elapsed)
        raise

    elapsed = time.perf_counter() - started
    logger.info("[%s] Completed with %s in %.2fs", request_id, response.status_code, elapsed)
    return response


@app.on_event("startup")
async def startup_event():
    if not _is_truthy(os.getenv("CLIP_WARMUP_ON_STARTUP", "1"), default=True):
        logger.info("CLIP warmup skipped by CLIP_WARMUP_ON_STARTUP.")
        return

    logger.info("Starting API and warming up CLIP model...")
    try:
        await asyncio.to_thread(warmup_clip_model)
        logger.info("CLIP model loaded successfully.")
    except Exception:
        logger.exception("CLIP model warmup failed. Requests will continue with safe defaults.")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
async def ready() -> dict[str, object]:
    gemini_status = get_gemini_config_status()
    clip_status = get_clip_status()
    reverse_status = get_reverse_search_status()
    reference_status = get_reference_dataset_status()

    reverse_ready = bool(reverse_status["enabled"])

    readiness_checks = {
        "gemini": bool(gemini_status["api_key_configured"]),
        "clip": bool(clip_status["loaded"]),
        "reverse_search": reverse_ready,
        "reference_dataset": bool(not reference_status["enabled"] or reference_status["record_count"] > 0),
    }
    overall_ready = all(readiness_checks.values())

    return {
        "status": "ready" if overall_ready else "degraded",
        "checks": readiness_checks,
        "details": {
            "gemini": gemini_status,
            "clip": clip_status,
            "reverse_search": reverse_status,
            "reference_dataset": reference_status,
        },
    }


@app.post("/analyze")
async def analyze(
    image: UploadFile = File(...),
    caption: str = Form(...),
    claimed_date: str | None = Form(None),
    claimed_location: str | None = Form(None),
):
    if not caption or not caption.strip():
        raise HTTPException(status_code=400, detail="caption is required")

    allowed_types = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
    if image.content_type not in allowed_types:
        raise HTTPException(status_code=400, detail="Only JPG, PNG, and WEBP are supported")

    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")

    max_size = 10 * 1024 * 1024
    if len(image_bytes) > max_size:
        raise HTTPException(status_code=400, detail="Image must be 10MB or smaller")

    try:
        pil_image = Image.open(BytesIO(image_bytes))
        pil_image = ImageOps.exif_transpose(pil_image).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid image file") from exc

    try:
        return await run_pipeline(
            image_bytes=image_bytes,
            image=pil_image,
            caption=caption.strip(),
            claimed_date=claimed_date.strip() if claimed_date else None,
            claimed_location=claimed_location.strip() if claimed_location else None,
        )
    except Exception:
        logger.exception("Unexpected pipeline failure")
        raise HTTPException(
            status_code=500,
            detail="Analysis failed unexpectedly. Please try again.",
        )
