from __future__ import annotations

from pathlib import Path
import os

BACKEND_ROOT = Path(__file__).resolve().parents[1]
ASSETS_ROOT = BACKEND_ROOT / "assets"

DEFAULT_DETECTIFY_ROOT = str(ASSETS_ROOT / "detectify")

DEFAULT_KEIRA_WEIGHTS = str(
    ASSETS_ROOT / "Real-vs-AI-Image-Detector" / "CNN_model_weight" / "model_weights.weights.h5"
)

DEFAULT_TEXT_BERT_DIR = str(ASSETS_ROOT / "bert_ai_detector")

DEFAULT_DETECTIFY_SEQUENCE = int(os.getenv("DETECTIFY_SEQUENCE", "60"))
DEFAULT_PDF_CHUNK_SIZE = int(os.getenv("PDF_CHUNK_SIZE", "220"))
