import asyncio
import os
import threading
from typing import Any

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


_model_lock = threading.Lock()
_clip_model: CLIPModel | None = None
_clip_processor: CLIPProcessor | None = None
_clip_model_error: str | None = None
DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"


def _local_files_only() -> bool:
    return os.getenv("CLIP_LOCAL_FILES_ONLY", "0").strip().lower() in {"1", "true", "yes"}


def get_clip_status() -> dict[str, Any]:
    return {
        "loaded": _clip_model is not None and _clip_processor is not None,
        "model": os.getenv("CLIP_MODEL_NAME", DEFAULT_CLIP_MODEL).strip() or DEFAULT_CLIP_MODEL,
        "error": _clip_model_error,
        "local_files_only": _local_files_only(),
    }


def _load_clip_once() -> tuple[CLIPModel, CLIPProcessor]:
    global _clip_model, _clip_processor, _clip_model_error

    if _clip_model is not None and _clip_processor is not None:
        return _clip_model, _clip_processor

    with _model_lock:
        if _clip_model is None or _clip_processor is None:
            model_name = os.getenv("CLIP_MODEL_NAME", DEFAULT_CLIP_MODEL).strip() or DEFAULT_CLIP_MODEL
            load_kwargs = {"local_files_only": _local_files_only()}

            try:
                _clip_model = CLIPModel.from_pretrained(model_name, **load_kwargs)
                _clip_processor = CLIPProcessor.from_pretrained(model_name, **load_kwargs)
                _clip_model.eval()
                _clip_model_error = None
            except Exception as exc:
                _clip_model = None
                _clip_processor = None
                _clip_model_error = f"{type(exc).__name__}: {exc}"
                raise RuntimeError(f"CLIP model load failed for '{model_name}': {_clip_model_error}") from exc

    return _clip_model, _clip_processor


def warmup_clip_model() -> None:
    _load_clip_once()


def _normalize_clip_score(raw_similarity: float) -> float:
    baseline = float(os.getenv("CLIP_SCORE_BASELINE", "0.50") or 0.50)
    scale = float(os.getenv("CLIP_SCORE_SCALE", "3.5") or 3.5)

    score = 50.0 + ((raw_similarity - baseline) * 100.0 * scale)
    return max(0.0, min(100.0, score))


def _compute_clip_similarity_sync(image: Image.Image, caption: str) -> dict[str, Any]:
    model, processor = _load_clip_once()

    if image.mode != "RGB":
        image = image.convert("RGB")

    inputs = processor(text=[caption], images=[image], return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = model(**inputs)

    image_embeds = outputs.image_embeds
    text_embeds = outputs.text_embeds

    image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
    text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

    cosine_score = torch.nn.functional.cosine_similarity(image_embeds, text_embeds).item()
    raw_similarity = max(0.0, min(1.0, (cosine_score + 1.0) / 2.0))
    normalized_score = _normalize_clip_score(raw_similarity)

    return {
        "raw_similarity": raw_similarity,
        "normalized_score": normalized_score,
        "model": os.getenv("CLIP_MODEL_NAME", DEFAULT_CLIP_MODEL).strip() or DEFAULT_CLIP_MODEL,
    }


async def compute_clip_similarity(image: Image.Image, caption: str) -> dict[str, Any]:
    return await asyncio.to_thread(_compute_clip_similarity_sync, image, caption)
