from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from functools import lru_cache
from pathlib import Path
import importlib
import re
import tempfile
import time
from typing import Any

import numpy as np
from PIL import Image

try:
    import torch
    from transformers import BertForSequenceClassification, BertTokenizer

    HF_TEXT_AVAILABLE = True
except Exception:
    HF_TEXT_AVAILABLE = False

from .hf_detectors import DetectionResult, build_multimodal_detector_registry

try:
    from . import splitter as pdf_splitter

    PDF_SPLITTER_AVAILABLE = True
except Exception:
    pdf_splitter = None
    PDF_SPLITTER_AVAILABLE = False


class ContentType(str, Enum):
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    TEXT = "text"
    UNKNOWN = "unknown"


class AuthenticityStatus(str, Enum):
    REAL = "real"
    SUSPICIOUS = "suspicious"
    AI = "ai"


@dataclass
class ContentPayload:
    file_path: str
    content_type: ContentType
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SystemOutput:
    status: str
    confidence: int
    content_type: str
    detected_issues: list[str]
    explanation: str
    module_scores: dict[str, int]
    processing_ms: int
    raw: dict[str, Any] = field(default_factory=dict)


class InputIngestionLayer:
    _EXT_MAP = {
        (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"): ContentType.IMAGE,
        (".mp4", ".avi", ".mov", ".mkv", ".webm"): ContentType.VIDEO,
        (".wav", ".mp3", ".ogg", ".flac", ".aac", ".m4a"): ContentType.AUDIO,
        (".txt", ".md", ".html", ".htm", ".csv", ".json", ".pdf"): ContentType.TEXT,
    }

    def ingest(self, file_path: str) -> ContentPayload:
        ext = Path(file_path).suffix.lower()
        content_type = ContentType.UNKNOWN
        for exts, candidate in self._EXT_MAP.items():
            if ext in exts:
                content_type = candidate
                break
        return ContentPayload(file_path=file_path, content_type=content_type)


class RealImagePreprocessor:
    def process(self, payload: ContentPayload) -> dict[str, Any]:
        features: dict[str, Any] = {"file_path": payload.file_path}
        try:
            image = Image.open(payload.file_path).convert("RGB")
            features["pil_image"] = image

            image_arr = np.asarray(image, dtype=np.float32) / 255.0
            gray = image_arr.mean(axis=2)

            h, w = gray.shape
            fft_mag = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
            cy, cx = h // 2, w // 2
            yy, xx = np.ogrid[:h, :w]
            radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
            high_mask = radius > min(h, w) * 0.22
            high_freq_ratio = float(fft_mag[high_mask].sum() / (fft_mag.sum() + 1e-6))

            edge_density = float(
                np.mean(np.abs(np.diff(gray, axis=0))) + np.mean(np.abs(np.diff(gray, axis=1)))
            )

            features.update(
                {
                    "image_array": image_arr,
                    "high_freq_ratio": high_freq_ratio,
                    "edge_density": edge_density,
                }
            )
        except Exception as exc:
            features["read_error"] = str(exc)
        return features


class RealAudioPreprocessor:
    def __init__(self) -> None:
        self.sf = self._optional_import("soundfile")
        self.librosa = self._optional_import("librosa")

    @staticmethod
    def _optional_import(module_name: str):
        try:
            return importlib.import_module(module_name)
        except Exception:
            return None

    def process(self, payload: ContentPayload) -> dict[str, Any]:
        features: dict[str, Any] = {"file_path": payload.file_path}
        waveform = None
        sample_rate = 16000
        target_sample_rate = 16000

        try:
            if self.sf is not None:
                waveform, sample_rate = self.sf.read(payload.file_path, always_2d=False)
            elif self.librosa is not None:
                waveform, sample_rate = self.librosa.load(payload.file_path, sr=None, mono=True)
            else:
                features["read_error"] = "audio dependency missing (soundfile/librosa)"
                return features
        except Exception as exc:
            features["read_error"] = str(exc)
            return features

        waveform_np = np.asarray(waveform, dtype=np.float32)
        if waveform_np.ndim > 1:
            waveform_np = waveform_np.mean(axis=1)

        original_sample_rate = int(sample_rate)
        if waveform_np.size and original_sample_rate != target_sample_rate:
            try:
                if self.librosa is not None:
                    waveform_np = self.librosa.resample(
                        waveform_np,
                        orig_sr=original_sample_rate,
                        target_sr=target_sample_rate,
                    )
                else:
                    target_len = max(
                        1,
                        int(round(waveform_np.shape[0] * (target_sample_rate / float(original_sample_rate)))),
                    )
                    src_idx = np.linspace(0.0, 1.0, num=waveform_np.shape[0], endpoint=True)
                    dst_idx = np.linspace(0.0, 1.0, num=target_len, endpoint=True)
                    waveform_np = np.interp(dst_idx, src_idx, waveform_np)

                waveform_np = np.asarray(waveform_np, dtype=np.float32).reshape(-1)
                sample_rate = target_sample_rate
                features["resampled_from_hz"] = original_sample_rate
            except Exception as exc:
                features["read_error"] = f"audio resampling failed: {exc}"
                return features

        features["waveform"] = waveform_np.reshape(-1)
        features["sample_rate"] = int(sample_rate)

        if waveform_np.size:
            signs = np.sign(waveform_np)
            zcr = float(np.mean(np.abs(np.diff(signs)) > 0))
            clipping_ratio = float(np.mean(np.abs(waveform_np) >= 0.98))

            frame_size = 1024
            hop = 512
            if waveform_np.size >= frame_size:
                frames = np.lib.stride_tricks.sliding_window_view(waveform_np, frame_size)[::hop]
                rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-8)
                rms_std = float(np.std(rms))
                rms_mean = float(np.mean(rms))
            else:
                rms_mean = float(np.sqrt(np.mean(waveform_np**2) + 1e-8))
                rms_std = 0.0

            features.update(
                {
                    "zcr": zcr,
                    "clipping_ratio": clipping_ratio,
                    "rms_std": rms_std,
                    "rms_mean": rms_mean,
                }
            )
        return features


class RealVideoPreprocessor:
    def process(self, payload: ContentPayload) -> dict[str, Any]:
        features: dict[str, Any] = {"video_path": payload.file_path, "file_path": payload.file_path}

        try:
            cv2 = importlib.import_module("cv2")
        except Exception:
            features["video_read_error"] = "opencv-python dependency missing"
            return features

        cap = cv2.VideoCapture(payload.file_path)
        if not cap.isOpened():
            features["video_read_error"] = "could not open video"
            return features

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sample_count = 24
        if total > 0:
            sample_count = max(2, min(sample_count, total))
            indices = np.linspace(0, total - 1, sample_count, dtype=int)
        else:
            indices = np.arange(sample_count)

        frames_gray: list[np.ndarray] = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, (96, 96)).astype(np.float32)
            frames_gray.append(g)

        cap.release()

        if len(frames_gray) < 2:
            features.update(
                {
                    "video_motion_mean": 0.0,
                    "video_motion_std": 0.0,
                    "frame_repeat_ratio": 1.0,
                    "sampled_frames": len(frames_gray),
                }
            )
            return features

        diffs = [
            float(np.mean(np.abs(frames_gray[i] - frames_gray[i - 1])))
            for i in range(1, len(frames_gray))
        ]
        diff_arr = np.asarray(diffs, dtype=np.float32)
        features.update(
            {
                "video_motion_mean": float(np.mean(diff_arr)),
                "video_motion_std": float(np.std(diff_arr)),
                "frame_repeat_ratio": float(np.mean(diff_arr < 2.0)),
                "sampled_frames": len(frames_gray),
            }
        )
        return features


class RealTextPreprocessor:
    def __init__(self, pdf_chunk_size: int = 220) -> None:
        self.pdf_chunk_size = max(80, int(pdf_chunk_size))

    def _extract_pdf_text_chunks(self, pdf_path: str) -> tuple[str, list[str], dict[str, Any], str | None]:
        if not PDF_SPLITTER_AVAILABLE or pdf_splitter is None:
            return "", [], {}, "PDF extraction dependencies unavailable (splitter/pdfplumber)"

        try:
            backend = "pymupdf" if getattr(pdf_splitter, "fitz", None) is not None else "pdfplumber"
            if backend == "pymupdf":
                extracted_pages = pdf_splitter.extract_pages_with_pymupdf(
                    pdf_path=pdf_path,
                    top_margin_ratio=0.08,
                    bottom_margin_ratio=0.08,
                    columns="auto",
                    keep_captions=False,
                )
            else:
                extracted_pages = pdf_splitter.extract_pages_with_pdfplumber(
                    pdf_path=pdf_path,
                    top_margin_ratio=0.08,
                    bottom_margin_ratio=0.08,
                    columns="auto",
                    keep_captions=False,
                )

            repeated_margin_lines = pdf_splitter.detect_repeated_margin_lines(
                [lines for _, lines in extracted_pages]
            )
            cleaned_lines, stats = pdf_splitter.clean_lines(
                page_lines=extracted_pages,
                repeated_margin_lines=repeated_margin_lines,
                keep_captions=False,
                keep_references=False,
                keep_page_markers=False,
                keep_front_matter=True,
            )

            full_text = pdf_splitter.reflow_lines(cleaned_lines)
            chunks = pdf_splitter.split_text_into_chunks(full_text, self.pdf_chunk_size)
            stats_dict = asdict(stats) if hasattr(stats, "__dataclass_fields__") else {}

            return (
                full_text,
                chunks,
                {
                    "backend": backend,
                    "chunk_size_words": self.pdf_chunk_size,
                    "chunk_count": len(chunks),
                    "stats": stats_dict,
                },
                None,
            )
        except Exception as exc:
            return "", [], {}, f"PDF extraction failed: {exc}"

    def process(self, payload: ContentPayload) -> dict[str, Any]:
        suffix = Path(payload.file_path).suffix.lower()
        text = ""
        text_chunks: list[str] = []
        source_type = "text"
        pdf_meta: dict[str, Any] = {}

        if suffix == ".pdf":
            source_type = "pdf"
            text, text_chunks, pdf_meta, err = self._extract_pdf_text_chunks(payload.file_path)
            if err is not None:
                return {
                    "text": "",
                    "text_chunks": [],
                    "source_type": source_type,
                    "pdf_meta": pdf_meta,
                    "read_error": err,
                    "token_count": 0,
                    "unique_ratio": 0.0,
                    "sentence_lengths": [],
                    "repeated_bigram_ratio": 0.0,
                }
        else:
            try:
                text = Path(payload.file_path).read_text(encoding="utf-8", errors="ignore")
            except Exception:
                text = ""

        words = re.findall(r"\b\w+\b", text.lower())
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
        sentence_lengths = [len(re.findall(r"\b\w+\b", s)) for s in sentences]
        bigrams = list(zip(words, words[1:]))
        repeated_bigram_ratio = (1 - (len(set(bigrams)) / len(bigrams))) if bigrams else 0.0

        return {
            "text": text,
            "text_chunks": text_chunks,
            "source_type": source_type,
            "pdf_meta": pdf_meta,
            "token_count": len(words),
            "unique_ratio": (len(set(words)) / len(words)) if words else 0.0,
            "sentence_lengths": sentence_lengths,
            "repeated_bigram_ratio": float(repeated_bigram_ratio),
        }


class LocalBertTextDetector:
    def __init__(self, name: str, model_dir: str) -> None:
        self.name = name
        self.model_dir = Path(model_dir)
        self.ready = False
        self.error: str | None = None
        self.device = "cpu"
        self.ai_index = 1
        self.id2label: dict[int, str] = {}

        if not HF_TEXT_AVAILABLE:
            self.error = "torch/transformers dependencies unavailable"
            return

        if not self.model_dir.exists():
            self.error = f"BERT model folder not found: {self.model_dir}"
            return

        try:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.tokenizer = BertTokenizer.from_pretrained(str(self.model_dir))
            self.model = BertForSequenceClassification.from_pretrained(str(self.model_dir)).to(self.device)
            self.model.eval()

            config_id2label = getattr(self.model.config, "id2label", {}) or {}
            normalized_labels: dict[int, str] = {}
            for key, value in config_id2label.items():
                try:
                    idx = int(key)
                except Exception:
                    continue
                normalized_labels[idx] = str(value)
            self.id2label = normalized_labels
            self.ai_index = self._resolve_ai_index()
            self.ready = True
        except Exception as exc:
            self.error = f"failed loading local BERT: {exc}"

    def _resolve_ai_index(self) -> int:
        if not self.id2label:
            return 1

        human_idx: int | None = None
        for idx, label in self.id2label.items():
            norm = label.lower().strip()
            if any(token in norm for token in ["ai", "generated", "machine", "fake"]):
                return idx
            if any(token in norm for token in ["human", "real", "authentic"]):
                human_idx = idx

        if human_idx is not None and len(self.id2label) == 2:
            return 1 - human_idx

        return 1 if len(self.id2label) > 1 else 0

    def _predict_ai_prob(self, text: str) -> float:
        inputs = self.tokenizer(
            text,
            max_length=256,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits
            if logits.shape[-1] == 1:
                return float(torch.sigmoid(logits.squeeze(-1)).item())

            probs = torch.softmax(logits, dim=-1).squeeze(0)
            return float(probs[self.ai_index].item())

    def detect(self, features: dict[str, Any]) -> DetectionResult:
        if not self.ready:
            reason = self.error or "unknown loading error"
            return DetectionResult(self.name, 0.0, [f"local BERT unavailable: {reason}"])

        text_chunks = features.get("text_chunks") or []
        source_type = str(features.get("source_type", "text"))

        if source_type == "pdf" and text_chunks:
            chunk_probs: list[float] = []
            for chunk in text_chunks:
                chunk_text = " ".join(str(chunk).split())
                if not chunk_text:
                    continue
                chunk_probs.append(self._predict_ai_prob(chunk_text))

            if not chunk_probs:
                return DetectionResult(self.name, 0.0, ["no usable PDF text chunks extracted"])

            ai_prob = float(np.mean(chunk_probs))
            chunk_details = {
                "chunk_count": len(chunk_probs),
                "chunk_scores": [round(float(score), 4) for score in chunk_probs[:30]],
                "aggregation": "mean",
            }
        else:
            text = str(features.get("text", "")).strip()
            if not text:
                return DetectionResult(self.name, 0.0, ["empty text content"])
            text = " ".join(text.split())
            if not text:
                return DetectionResult(self.name, 0.0, ["text empty after normalization"])
            ai_prob = self._predict_ai_prob(text)
            chunk_details = {
                "chunk_count": 1,
                "chunk_scores": [round(float(ai_prob), 4)],
                "aggregation": "single",
            }

        issues = []
        if ai_prob > 0.60:
            issues.append("Local BERT model predicts AI-generated writing")

        pred_label = "AI" if ai_prob >= 0.5 else "HUMAN"
        return DetectionResult(
            module_name=self.name,
            score=round(max(0.0, min(1.0, ai_prob)), 4),
            detected_issues=issues,
            raw_features={
                "model_dir": str(self.model_dir),
                "ai_probability": round(ai_prob, 4),
                "predicted_label": pred_label,
                "ai_index": self.ai_index,
                "id2label": self.id2label,
                "source_type": source_type,
                "chunking": chunk_details,
                "pdf_meta": features.get("pdf_meta", {}),
            },
        )


class KeiraCNNImageDetector:
    def __init__(self, name: str, weights_path: str) -> None:
        self.name = name
        self.weights_path = Path(weights_path)
        self.ready = False
        self.error: str | None = None
        self.tf: Any | None = None

        try:
            self.tf = importlib.import_module("tensorflow")
        except Exception:
            self.error = "tensorflow not available"
            return

        try:
            self.model = self._build_model()
            if not self.weights_path.exists():
                self.error = f"weights file not found: {self.weights_path}"
                return

            self.model.load_weights(str(self.weights_path))
            self.ready = True
        except Exception as exc:
            self.error = str(exc)

    def _build_model(self) -> Any:
        if self.tf is None:
            raise RuntimeError("tensorflow not initialized")

        layers = self.tf.keras.layers
        model = self.tf.keras.Sequential()
        model.add(
            layers.Conv2D(
                filters=16,
                kernel_size=(3, 3),
                strides=(1, 1),
                activation="relu",
                input_shape=(256, 256, 3),
            )
        )
        model.add(layers.BatchNormalization())
        model.add(layers.MaxPooling2D())

        model.add(layers.Conv2D(filters=32, kernel_size=(3, 3), activation="relu"))
        model.add(layers.BatchNormalization())
        model.add(layers.MaxPooling2D())

        model.add(layers.Conv2D(filters=64, kernel_size=(3, 3), activation="relu"))
        model.add(layers.BatchNormalization())
        model.add(layers.MaxPooling2D())

        model.add(layers.Flatten())
        model.add(layers.Dense(512, activation="relu"))
        model.add(layers.Dropout(0.09))
        model.add(layers.Dense(1, activation="sigmoid"))
        model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        return model

    def detect(self, features: dict[str, Any]) -> DetectionResult:
        image = features.get("pil_image")
        if image is None:
            return DetectionResult(self.name, 0.0, ["image could not be read"])

        if not self.ready:
            reason = self.error or "unknown loading error"
            return DetectionResult(self.name, 0.0, [f"Keira CNN unavailable: {reason}"])

        try:
            resized = image.resize((256, 256), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            arr = np.expand_dims(arr, axis=0)

            pred = self.model.predict(arr, verbose=0)
            real_prob = float(pred[0][0])
            ai_prob = float(max(0.0, min(1.0, 1.0 - real_prob)))

            issues = []
            if ai_prob > 0.60:
                issues.append("Keira CNN predicts likely AI-generated image")
            elif ai_prob > 0.35:
                issues.append("Keira CNN detected moderate synthetic-image cues")

            return DetectionResult(
                module_name=self.name,
                score=round(ai_prob, 4),
                detected_issues=issues,
                raw_features={
                    "weights": str(self.weights_path),
                    "real_probability": round(real_prob, 4),
                    "ai_probability": round(ai_prob, 4),
                },
            )
        except Exception as exc:
            return DetectionResult(self.name, 0.0, [f"Keira CNN inference failed: {exc}"])


class ImageFrequencyHeuristicDetector:
    def __init__(self, name: str) -> None:
        self.name = name

    def detect(self, features: dict[str, Any]) -> DetectionResult:
        high_freq_ratio = float(features.get("high_freq_ratio", 0.0))
        edge_density = float(features.get("edge_density", 0.0))

        hf_component = min(1.0, high_freq_ratio * 10.0)
        edge_component = max(0.0, 1.0 - min(1.0, edge_density * 6.0))
        score = float(max(0.0, min(1.0, 0.65 * hf_component + 0.35 * edge_component)))

        issues = []
        if score > 0.60:
            issues.append("Unusual high-frequency texture pattern detected")

        return DetectionResult(
            module_name=self.name,
            score=round(score, 4),
            detected_issues=issues,
            raw_features={
                "high_freq_ratio": round(high_freq_ratio, 4),
                "edge_density": round(edge_density, 4),
            },
        )


class AudioProsodyHeuristicDetector:
    def __init__(self, name: str) -> None:
        self.name = name

    def detect(self, features: dict[str, Any]) -> DetectionResult:
        zcr = float(features.get("zcr", 0.0))
        rms_std = float(features.get("rms_std", 0.0))

        zcr_component = max(0.0, 1.0 - min(1.0, zcr / 0.08))
        rms_component = max(0.0, 1.0 - min(1.0, rms_std * 14.0))
        score = float(max(0.0, min(1.0, 0.55 * rms_component + 0.45 * zcr_component)))

        issues = []
        if score > 0.60:
            issues.append("Prosody and temporal dynamics look unnaturally stable")

        return DetectionResult(
            module_name=self.name,
            score=round(score, 4),
            detected_issues=issues,
            raw_features={"zcr": round(zcr, 4), "rms_std": round(rms_std, 4)},
        )


class AudioClippingHeuristicDetector:
    def __init__(self, name: str) -> None:
        self.name = name

    def detect(self, features: dict[str, Any]) -> DetectionResult:
        clipping_ratio = float(features.get("clipping_ratio", 0.0))
        score = float(max(0.0, min(1.0, clipping_ratio * 25.0)))

        issues = []
        if score > 0.50:
            issues.append("Amplitude clipping artifacts detected in waveform")

        return DetectionResult(
            module_name=self.name,
            score=round(score, 4),
            detected_issues=issues,
            raw_features={"clipping_ratio": round(clipping_ratio, 4)},
        )


class VideoTemporalJitterDetector:
    def __init__(self, name: str) -> None:
        self.name = name

    def detect(self, features: dict[str, Any]) -> DetectionResult:
        motion_std = float(features.get("video_motion_std", 0.0))
        score = float(max(0.0, min(1.0, motion_std / 20.0)))

        issues = []
        if score > 0.60:
            issues.append("Frame-to-frame temporal jitter is unusually high")

        return DetectionResult(
            module_name=self.name,
            score=round(score, 4),
            detected_issues=issues,
            raw_features={"video_motion_std": round(motion_std, 4)},
        )


class VideoFrameRepetitionDetector:
    def __init__(self, name: str) -> None:
        self.name = name

    def detect(self, features: dict[str, Any]) -> DetectionResult:
        frame_repeat_ratio = float(features.get("frame_repeat_ratio", 0.0))
        score = float(max(0.0, min(1.0, frame_repeat_ratio * 1.4)))

        issues = []
        if score > 0.60:
            issues.append("Consecutive frame repetition pattern looks synthetic")

        return DetectionResult(
            module_name=self.name,
            score=round(score, 4),
            detected_issues=issues,
            raw_features={"frame_repeat_ratio": round(frame_repeat_ratio, 4)},
        )


MODULE_WEIGHTS = {
    "HF-Image-Deepfake": 0.46,
    "Keira-CNN-Image-Detector": 0.46,
    "Image-Frequency-Heuristic": 0.08,
    "HF-Audio-Deepfake": 0.55,
    "Audio-Prosody-Heuristic": 0.30,
    "Audio-Clipping-Heuristic": 0.15,
    "Detectify-Video-Deepfake": 0.60,
    "Video-Temporal-Jitter-Heuristic": 0.25,
    "Video-Frame-Repetition-Heuristic": 0.15,
    "Local-BERT-AI-Detector": 1.00,
}


DEFAULT_PARAMS = {
    "image": {"a": 1.8, "b": -0.4},
    "audio": {"a": 2.0, "b": -0.5},
    "video": {"a": 2.8, "b": -1.15},
    "text": {"a": 2.2, "b": -0.6},
}


def platt_calibrate(
    raw: float,
    content_type: str,
    calibration_params: dict[str, dict[str, float]] | None = None,
) -> float:
    params = calibration_params or DEFAULT_PARAMS
    ct = str(content_type).lower().strip()
    selected = params.get(ct, params["image"])

    a = float(selected.get("a", 1.8))
    b = float(selected.get("b", -0.4))
    raw = float(max(0.0, min(1.0, raw)))
    return float(1 / (1 + np.exp(-(a * raw + b))))


def score_to_status(score: float) -> AuthenticityStatus:
    if score < 0.65:
        return AuthenticityStatus.REAL
    return AuthenticityStatus.AI


def build_explanation(status: AuthenticityStatus, issues: list[str]) -> str:
    if status == AuthenticityStatus.REAL:
        return "No strong manipulation signals were detected across the active detectors."
    return "High-confidence synthetic generation indicators were detected. Key signals: " + "; ".join(issues[:4])


@lru_cache(maxsize=8)
def load_detectors(
    detectify_root: str,
    detectify_sequence: int,
    keira_cnn_weights: str,
    text_bert_dir: str,
):
    detectors = build_multimodal_detector_registry(
        image_repo_id="prithivMLmods/deepfake-detector-model-v1",
        audio_repo_id="MelodyMachine/Deepfake-audio-detection-V2",
        detectify_repo_root=detectify_root,
        detectify_sequence_length=detectify_sequence,
    )
    detectors["image_cnn"] = KeiraCNNImageDetector("Keira-CNN-Image-Detector", keira_cnn_weights)
    detectors["text"] = LocalBertTextDetector("Local-BERT-AI-Detector", text_bert_dir)
    return detectors


def clear_detector_cache() -> None:
    load_detectors.cache_clear()


def analyze_file(
    file_name: str,
    raw_bytes: bytes,
    detectify_root: str,
    detectify_sequence: int,
    keira_cnn_weights: str,
    text_bert_dir: str,
    pdf_chunk_size: int,
) -> SystemOutput:
    start = time.time()
    ingestion = InputIngestionLayer()

    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file_name).suffix) as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name

    try:
        payload = ingestion.ingest(tmp_path)
        if payload.content_type == ContentType.UNKNOWN:
            raise ValueError("Unsupported file type")

        preprocessors = {
            ContentType.IMAGE: RealImagePreprocessor(),
            ContentType.AUDIO: RealAudioPreprocessor(),
            ContentType.VIDEO: RealVideoPreprocessor(),
            ContentType.TEXT: RealTextPreprocessor(pdf_chunk_size=pdf_chunk_size),
        }

        model_registry = load_detectors(detectify_root, detectify_sequence, keira_cnn_weights, text_bert_dir)

        if payload.content_type == ContentType.TEXT:
            text_model = model_registry.get("text")
            detectors = [text_model] if text_model is not None else []
        elif payload.content_type == ContentType.IMAGE:
            detectors = [
                model_registry["image"],
            ]
            image_cnn = model_registry.get("image_cnn")
            if image_cnn is not None and getattr(image_cnn, "ready", False):
                detectors.append(image_cnn)
            detectors.extend(
                [
                    ImageFrequencyHeuristicDetector("Image-Frequency-Heuristic"),
                ]
            )
        elif payload.content_type == ContentType.AUDIO:
            detectors = [
                model_registry["audio"],
                AudioProsodyHeuristicDetector("Audio-Prosody-Heuristic"),
                AudioClippingHeuristicDetector("Audio-Clipping-Heuristic"),
            ]
        elif payload.content_type == ContentType.VIDEO:
            detectors = [
                model_registry["video"],
                VideoTemporalJitterDetector("Video-Temporal-Jitter-Heuristic"),
                VideoFrameRepetitionDetector("Video-Frame-Repetition-Heuristic"),
            ]
        else:
            detectors = []

        features = preprocessors[payload.content_type].process(payload)
        results = [det.detect(features) for det in detectors]

        weighted_sum = 0.0
        total_weight = 0.0
        for result in results:
            w = MODULE_WEIGHTS.get(result.module_name, 0.30)
            weighted_sum += w * result.score
            total_weight += w

        raw_score = weighted_sum / total_weight if total_weight else 0.0
        final_score = float(platt_calibrate(raw_score, payload.content_type.value))
        status = score_to_status(final_score)

        issues = [issue for result in results for issue in result.detected_issues]
        module_scores = {result.module_name: int(round(result.score * 100)) for result in results}

        return SystemOutput(
            status=status.value,
            confidence=int(round(final_score * 100)),
            content_type=payload.content_type.value,
            detected_issues=issues,
            explanation=build_explanation(status, issues),
            module_scores=module_scores,
            processing_ms=int(round((time.time() - start) * 1000)),
            raw={
                "results": [asdict(r) for r in results],
                "raw_score": round(raw_score, 4),
                "final_score": round(final_score, 4),
                "calibration": DEFAULT_PARAMS.get(payload.content_type.value, DEFAULT_PARAMS["image"]),
                "detectors_ready": {
                    "image": getattr(model_registry.get("image"), "ready", None),
                    "image_cnn": getattr(model_registry.get("image_cnn"), "ready", None),
                    "audio": getattr(model_registry.get("audio"), "ready", None),
                    "video": getattr(model_registry.get("video"), "ready", None),
                    "text": getattr(model_registry.get("text"), "ready", None),
                    "text_model_dir": text_bert_dir,
                },
            },
        )
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass
