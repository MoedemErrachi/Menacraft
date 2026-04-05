from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .config import (
    DEFAULT_DETECTIFY_ROOT,
    DEFAULT_DETECTIFY_SEQUENCE,
    DEFAULT_KEIRA_WEIGHTS,
    DEFAULT_PDF_CHUNK_SIZE,
    DEFAULT_TEXT_BERT_DIR,
)
from .pipeline import analyze_file
from .schemas import TextAnalyzeRequest

app = FastAPI(
    title="Content Authenticity Detection API",
    description="Independent FastAPI backend for multimodal authenticity detection.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _run_analysis(
    file_name: str,
    raw_bytes: bytes,
) -> dict[str, Any]:
    # Keep model assets immutable and backend-local.
    model_paths = {
        "detectify_root": DEFAULT_DETECTIFY_ROOT,
        "keira_cnn_weights": DEFAULT_KEIRA_WEIGHTS,
        "text_bert_dir": DEFAULT_TEXT_BERT_DIR,
    }

    missing = [path for path in model_paths.values() if not Path(path).exists()]
    if missing:
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Backend model assets are missing",
                "missing_paths": missing,
            },
        )

    try:
        output = analyze_file(
            file_name=file_name,
            raw_bytes=raw_bytes,
            detectify_root=DEFAULT_DETECTIFY_ROOT,
            detectify_sequence=int(DEFAULT_DETECTIFY_SEQUENCE),
            keira_cnn_weights=DEFAULT_KEIRA_WEIGHTS,
            text_bert_dir=DEFAULT_TEXT_BERT_DIR,
            pdf_chunk_size=int(DEFAULT_PDF_CHUNK_SIZE),
        )
        return asdict(output)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "content-authenticity-api",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze/file")
async def analyze_uploaded_file(
    file: UploadFile = File(...),
) -> dict[str, Any]:
    file_name = file.filename or "uploaded_file.bin"
    raw_bytes = await file.read()

    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    return _run_analysis(
        file_name=file_name,
        raw_bytes=raw_bytes,
    )


@app.post("/analyze/text")
def analyze_text(payload: TextAnalyzeRequest) -> dict[str, Any]:
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text payload is empty")

    return _run_analysis(
        file_name="text_input.txt",
        raw_bytes=text.encode("utf-8"),
    )
