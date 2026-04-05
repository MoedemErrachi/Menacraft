from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
import importlib
import json
import re
import tempfile
import time
from typing import Any

import numpy as np
from PIL import Image
import streamlit as st

try:
    import torch
    import torch.nn as nn
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, BertForSequenceClassification, BertTokenizer, RobertaConfig, RobertaModel

    HF_TEXT_AVAILABLE = True
except Exception:
    HF_TEXT_AVAILABLE = False

from hf_detectors import DetectionResult, build_multimodal_detector_registry

try:
    import splitter as pdf_splitter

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

            # Lightweight artifact features for extra ensemble detectors.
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

        cv2 = importlib.import_module("cv2")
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

            return full_text, chunks, {
                "backend": backend,
                "chunk_size_words": self.pdf_chunk_size,
                "chunk_count": len(chunks),
                "stats": stats_dict,
            }, None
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


URL_PATTERN = re.compile(r"http[s]?://\S+")
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
HOMOGLYPH_MAP = {
    "Ð": "A",
    "Ð’": "B",
    "Ð•": "E",
    "Ðš": "K",
    "Ðœ": "M",
    "Ð": "H",
    "Ðž": "O",
    "Ð ": "P",
    "Ð¡": "C",
    "Ð¢": "T",
    "Ð¥": "X",
    "Ð°": "a",
    "Ðµ": "e",
    "Ð¾": "o",
    "Ñ€": "p",
    "Ñ": "c",
    "Ñƒ": "y",
    "Ñ…": "x",
}


def _normalize_text_for_sa_detector(text: str) -> str:
    cleaned = text.replace("\u200B", " ").replace("\ufeff", "")
    cleaned = "".join(HOMOGLYPH_MAP.get(ch, ch) for ch in cleaned)
    cleaned = URL_PATTERN.sub(" ", cleaned)
    cleaned = EMAIL_PATTERN.sub(" ", cleaned)
    cleaned = " ".join(cleaned.split())
    return cleaned.strip()


class _SARobertaClassifier(nn.Module):
    def __init__(self, config_dict: dict[str, Any]):
        super().__init__()
        pretrain_checkpoint = str(config_dict.get("pretrain_checkpoint", "FacebookAI/roberta-large"))
        base_cfg = RobertaConfig.from_pretrained(pretrain_checkpoint)
        self.roberta = RobertaModel(base_cfg, add_pooling_layer=False)
        self.dropout = nn.Dropout(float(config_dict.get("classifier_dropout", 0.1)))
        self.dense = nn.Linear(self.roberta.config.hidden_size, int(config_dict.get("num_labels", 1)))

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.FloatTensor | None = None,
        token_type_ids: torch.LongTensor | None = None,
    ) -> torch.Tensor:
        outputs = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        x = outputs[0][:, 0, :]
        x = self.dropout(x)
        return self.dense(x)


class HuggingFaceTextDetector:
    def __init__(self, name: str, repo_id: str) -> None:
        self.name = name
        self.repo_id = repo_id
        self.ready = False
        self.id2label: dict[int, str] = {}
        self.device = "cpu"

        if not HF_TEXT_AVAILABLE:
            return

        try:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)

            cfg_path = hf_hub_download(repo_id, "config.json")
            cfg_dict = json.loads(Path(cfg_path).read_text(encoding="utf-8"))

            self.model = _SARobertaClassifier(cfg_dict).to(self.device)
            weights_path = hf_hub_download(repo_id, "model.safetensors")
            state_dict = load_file(weights_path)
            self.model.load_state_dict(state_dict, strict=True)
            self.model.eval()

            config_labels = cfg_dict.get("id2label", {}) or {}
            normalized_labels: dict[int, str] = {}
            for key, value in config_labels.items():
                try:
                    idx = int(key)
                except Exception:
                    continue
                normalized_labels[idx] = str(value)

            self.id2label = normalized_labels
            self.ready = True
        except Exception as exc:
            print(f"[HuggingFaceTextDetector] failed loading {repo_id}: {exc}")

    def detect(self, features: dict[str, Any]) -> DetectionResult:
        text = str(features.get("text", "")).strip()
        if not text:
            return DetectionResult(self.name, 0.0, ["empty text content"])

        if not self.ready:
            return DetectionResult(self.name, 0.0, ["HF text model unavailable"])

        text = _normalize_text_for_sa_detector(text)
        if not text:
            return DetectionResult(self.name, 0.0, ["text empty after normalization"]) 

        inputs = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=512,
            padding="longest",
            truncation=True,
            return_token_type_ids=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs)
            ai_prob = float(torch.sigmoid(logits).squeeze(1).item())

        pred_label = self.id2label.get(0, "GENERATED") if ai_prob >= 0.5 else "HUMAN"

        issues = []
        if ai_prob > 0.60:
            issues.append("SuperAnnotate text model predicts AI-generated writing")

        return DetectionResult(
            module_name=self.name,
            score=round(max(0.0, min(1.0, ai_prob)), 4),
            detected_issues=issues,
            raw_features={
                "repo_id": self.repo_id,
                "generated_prob": round(ai_prob, 4),
                "predicted_label": pred_label,
            },
        )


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


class TextRepetitionDetector:
    def __init__(self, name: str) -> None:
        self.name = name

    def detect(self, features: dict[str, Any]) -> DetectionResult:
        repeated_bigram_ratio = float(features.get("repeated_bigram_ratio", 0.0))
        score = float(max(0.0, min(1.0, repeated_bigram_ratio * 2.0)))

        issues = []
        if score > 0.55:
            issues.append("High phrase repetition rate suggests templated generation")

        return DetectionResult(
            module_name=self.name,
            score=round(score, 4),
            detected_issues=issues,
            raw_features={"repeated_bigram_ratio": round(repeated_bigram_ratio, 4)},
        )


class PerplexityHeuristicDetector:
    def __init__(self, name: str) -> None:
        self.name = name

    def detect(self, features: dict[str, Any]) -> DetectionResult:
        sentence_lengths = features.get("sentence_lengths", [])
        unique_ratio = float(features.get("unique_ratio", 0.0))
        token_count = int(features.get("token_count", 0))

        if token_count == 0:
            return DetectionResult(self.name, 0.0, ["empty text content"])

        mean_len = float(np.mean(sentence_lengths)) if sentence_lengths else 0.0
        std_len = float(np.std(sentence_lengths)) if sentence_lengths else 0.0
        burstiness = std_len / (mean_len + 1e-6) if mean_len else 0.0

        # Heuristic: lower burstiness and lower lexical variety can indicate synthetic text.
        score = 0.60 * (1.0 - min(1.0, burstiness)) + 0.40 * (1.0 - unique_ratio)
        score = float(max(0.0, min(1.0, score)))

        issues = []
        if score > 0.60:
            issues.append("Text rhythm and lexical diversity resemble synthetic generation")

        return DetectionResult(
            module_name=self.name,
            score=round(score, 4),
            detected_issues=issues,
            raw_features={
                "burstiness": round(burstiness, 4),
                "unique_ratio": round(unique_ratio, 4),
                "token_count": token_count,
            },
        )


class StylometryHeuristicDetector:
    def __init__(self, name: str) -> None:
        self.name = name

    def detect(self, features: dict[str, Any]) -> DetectionResult:
        text = str(features.get("text", ""))
        token_count = int(features.get("token_count", 0))

        if token_count == 0:
            return DetectionResult(self.name, 0.0, ["empty text content"])

        punctuation_ratio = sum(ch in ",;:()[]{}" for ch in text) / max(1, len(text))
        avg_word_len = float(np.mean([len(w) for w in re.findall(r"\b\w+\b", text)])) if text else 0.0

        score = 0.5 * min(1.0, avg_word_len / 8.0) + 0.5 * max(0.0, 1.0 - punctuation_ratio * 40)
        score = float(max(0.0, min(1.0, score)))

        issues = []
        if score > 0.65:
            issues.append("Stylometric profile is weakly consistent with machine-generated prose")

        return DetectionResult(
            module_name=self.name,
            score=round(score, 4),
            detected_issues=issues,
            raw_features={
                "avg_word_len": round(avg_word_len, 4),
                "punctuation_ratio": round(punctuation_ratio, 4),
                "token_count": token_count,
            },
        )


MODULE_WEIGHTS = {
    # IMAGE: Give more weight to better-performing detector
    "HF-Image-Deepfake": 0.46,  # Increased from 0.40
    "Keira-CNN-Image-Detector": 0.46,  # Increased from 0.40
    "Image-Frequency-Heuristic": 0.08,
    
    # AUDIO: Balance better
    "HF-Audio-Deepfake": 0.55,  # Decreased from 0.60
    "Audio-Prosody-Heuristic": 0.30,  # Increased from 0.25
    "Audio-Clipping-Heuristic": 0.15,  # Unchanged
    
    # VIDEO: prioritize primary model and reduce jitter false positives.
    "Detectify-Video-Deepfake": 0.60,
    "Video-Temporal-Jitter-Heuristic": 0.25,
    "Video-Frame-Repetition-Heuristic": 0.15,
    
    # TEXT: user-trained local BERT only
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


@st.cache_resource(show_spinner=False)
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


def render_detection_output(output: SystemOutput, show_raw: bool) -> None:
    st.markdown("### Decision")
    st.markdown(
        f"""
        <div class='metric-card'>
            <div><b>Status:</b> {output.status}</div>
            <div><b>Confidence:</b> <span class='mono'>{output.confidence}%</span></div>
            <div><b>Content Type:</b> {output.content_type}</div>
            <div><b>Latency:</b> <span class='mono'>{output.processing_ms} ms</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.progress(min(max(output.confidence, 0), 100) / 100)
    st.caption(output.explanation)

    st.markdown("### Module Scores")
    if output.module_scores:
        for mod_name, mod_score in output.module_scores.items():
            st.write(f"- {mod_name}: {mod_score}%")
    else:
        st.write("No module scores available")

    st.markdown("### Suspicious Signals")
    if output.detected_issues:
        for issue in output.detected_issues:
            st.write(f"- {issue}")
    else:
        st.write("No suspicious signals were flagged.")

    if show_raw:
        st.markdown("### Raw Output")
        st.json(asdict(output))


def render_app() -> None:
    st.set_page_config(page_title="Content Authenticity UI", page_icon="CA", layout="wide")

    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Mono:wght@400;500&display=swap');
        html, body, [class*='css'] {
            font-family: 'Space Grotesk', sans-serif;
        }
        .stApp {
            background: radial-gradient(circle at 15% 20%, #f8f4ec 0%, #f2e4d6 30%, #efe9de 60%, #f8f6f1 100%);
        }
        .hero {
            padding: 1rem 1.2rem;
            border-radius: 16px;
            border: 1px solid #d8cbbd;
            background: rgba(255,255,255,0.72);
            box-shadow: 0 8px 28px rgba(60,45,30,0.08);
            margin-bottom: 0.8rem;
        }
        .hero h1 {
            margin: 0;
            letter-spacing: 0.4px;
            color: #2f2620;
        }
        .hero p {
            margin: 0.35rem 0 0;
            color: #4a3d33;
            font-size: 0.98rem;
        }
        .metric-card {
            border: 1px solid #d8cbbd;
            border-radius: 14px;
            padding: 0.9rem;
            background: rgba(255,255,255,0.76);
        }
        .mono {
            font-family: 'IBM Plex Mono', monospace;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class='hero'>
            <h1>Content Authenticity Detection</h1>
            <p>Image: prithivMLmods/deepfake-detector-model-v1 + Keira CNN | Audio: MelodyMachine/Deepfake-audio-detection-V2 | Video: Detectify checkpoint | Text: your local BERT model</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.subheader("Pipeline Settings")
        detectify_root = st.text_input("Detectify folder", value="detectify")
        detectify_sequence = st.slider("Detectify sequence length", min_value=20, max_value=100, value=60, step=20)
        keira_cnn_weights = st.text_input(
            "Keira CNN weights",
            value="Real-vs-AI-Image-Detector/CNN_model_weight/model_weights.weights.h5",
        )
        text_bert_dir = st.text_input("Text BERT folder", value="bert_ai_detector")
        pdf_chunk_size = st.number_input(
            "PDF chunk size (words)",
            min_value=80,
            max_value=2000,
            value=220,
            step=20,
        )
        show_raw = st.toggle("Show raw detector output", value=False)
        st.caption("Use sequence length 60 for model_97_acc_60_frames_FF_data.pt")

    tab_upload, tab_chat = st.tabs(["File Analyzer", "Text Chat Bot"])

    with tab_upload:
        uploaded = st.file_uploader(
            "Upload image, video, audio, or text",
            type=["jpg", "jpeg", "png", "webp", "bmp", "mp4", "avi", "mov", "mkv", "webm", "wav", "mp3", "ogg", "flac", "aac", "m4a", "txt", "md", "html", "htm", "csv", "json", "pdf"],
            accept_multiple_files=False,
        )

        if uploaded is None:
            st.info("Upload one file to run analysis.")
        else:
            file_bytes = uploaded.getvalue()
            st.write(f"Selected file: {uploaded.name}")

            col_preview, col_result = st.columns([1, 1], gap="large")

            with col_preview:
                suffix = Path(uploaded.name).suffix.lower()
                if suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                    st.image(file_bytes, caption="Uploaded image", use_container_width=True)
                elif suffix in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
                    st.video(file_bytes)
                elif suffix in {".wav", ".mp3", ".ogg", ".flac", ".aac", ".m4a"}:
                    st.audio(file_bytes)
                elif suffix == ".pdf":
                    st.caption("PDF document uploaded. The app will extract cleaned text chunks using splitter workflow.")
                    st.write(f"Document size: {len(file_bytes) // 1024} KB")
                else:
                    preview_text = file_bytes[:2500].decode("utf-8", errors="ignore")
                    st.text_area("Text preview", value=preview_text, height=260)

            with col_result:
                if st.button("Analyze Authenticity", type="primary", use_container_width=True):
                    with st.spinner("Running detectors..."):
                        try:
                            output = analyze_file(
                                uploaded.name,
                                file_bytes,
                                detectify_root,
                                detectify_sequence,
                                keira_cnn_weights,
                                text_bert_dir,
                                int(pdf_chunk_size),
                            )
                        except Exception as exc:
                            st.error(f"Analysis failed: {exc}")
                            output = None

                    if output is not None:
                        render_detection_output(output, show_raw)

    with tab_chat:
        st.markdown("### Text Chat Bot")
        st.caption("Paste text and analyze it.")

        if "text_bot_last_output" not in st.session_state:
            st.session_state.text_bot_last_output = None
        if "text_bot_last_error" not in st.session_state:
            st.session_state.text_bot_last_error = ""

        chat_col_left, chat_col_right = st.columns([1, 1], gap="large")

        with chat_col_left:
            with st.form("text_bot_form"):
                pasted_text = st.text_area(
                    "Paste text",
                    height=260,
                    placeholder="Paste paragraph(s) here...",
                    key="text_bot_input",
                )
                send_clicked = st.form_submit_button("Analyze Text", type="primary", use_container_width=True)

            clear_clicked = st.button("Clear Last Result", use_container_width=True, key="text_bot_clear")

            if clear_clicked:
                st.session_state.text_bot_last_output = None
                st.session_state.text_bot_last_error = ""
                st.rerun()

            if send_clicked:
                prompt = pasted_text.strip()
                if not prompt:
                    st.warning("Paste some text first.")
                else:
                    with st.spinner("Running text detectors..."):
                        try:
                            output = analyze_file(
                                "chat_input.txt",
                                prompt.encode("utf-8"),
                                detectify_root,
                                detectify_sequence,
                                keira_cnn_weights,
                                text_bert_dir,
                                int(pdf_chunk_size),
                            )
                        except Exception as exc:
                            st.session_state.text_bot_last_output = None
                            st.session_state.text_bot_last_error = f"Analysis failed: {exc}"
                        else:
                            st.session_state.text_bot_last_output = asdict(output)
                            st.session_state.text_bot_last_error = ""

        with chat_col_right:
            if st.session_state.text_bot_last_error:
                st.error(st.session_state.text_bot_last_error)

            last_output = st.session_state.text_bot_last_output
            if last_output is not None:
                render_detection_output(SystemOutput(**last_output), show_raw)
            elif not st.session_state.text_bot_last_error:
                st.info("No result yet. Paste text and click Analyze Text.")


if __name__ == "__main__":
    render_app()
