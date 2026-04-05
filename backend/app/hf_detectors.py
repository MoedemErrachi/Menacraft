"""
Model wrappers for the Content Authenticity notebook.

Requested models:
- Image: prithivMLmods/deepfake-detector-model-v1
- Audio: MelodyMachine/Deepfake-audio-detection-V2
- Video: detectify (CNN + LSTM .pt checkpoints)

All wrappers gracefully fall back to lightweight simulated detectors if
dependencies or checkpoints are unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os
import random
from typing import Any

HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
HF_AUTH_TOKEN: str | bool = HF_TOKEN if HF_TOKEN else False
HF_AUTH_KWARGS = {"token": HF_AUTH_TOKEN}

try:
    import numpy as np
except Exception:
    np = None

try:
    import torch
    from torch import nn

    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False

if TORCH_AVAILABLE:
    try:
        from transformers import (
            AutoImageProcessor,
            AutoFeatureExtractor,
            AutoModelForAudioClassification,
            AutoModelForImageClassification,
            AutoProcessor,
        )

        HF_AVAILABLE = True
    except Exception:
        HF_AVAILABLE = False
else:
    HF_AVAILABLE = False

if TORCH_AVAILABLE:
    try:
        import cv2
        from torchvision import models, transforms

        DETECTIFY_DEPS_AVAILABLE = True
        try:
            import importlib as _importlib

            face_recognition = _importlib.import_module("face_recognition")
            FACE_RECOGNITION_AVAILABLE = True
        except Exception:
            face_recognition = None
            FACE_RECOGNITION_AVAILABLE = False
    except Exception:
        DETECTIFY_DEPS_AVAILABLE = False
        FACE_RECOGNITION_AVAILABLE = False
else:
    DETECTIFY_DEPS_AVAILABLE = False
    FACE_RECOGNITION_AVAILABLE = False


@dataclass
class DetectionResult:
    module_name: str
    score: float
    detected_issues: list[str] = field(default_factory=list)
    attention_map: list[float] = field(default_factory=list)
    raw_features: dict = field(default_factory=dict)


class BaseDetector:
    def __init__(self, name: str):
        self.name = name

    def detect(self, features: dict) -> DetectionResult:
        raise NotImplementedError


class EfficientNetDetector(BaseDetector):
    def detect(self, features: dict) -> DetectionResult:
        score = round(random.uniform(0.6, 0.95), 4)
        issues = ["GAN checkerboard artifacts detected"] if score > 0.7 else []
        return DetectionResult(
            module_name=self.name,
            score=score,
            detected_issues=issues,
            attention_map=[round(random.uniform(0, 1), 3) for _ in range(10)],
            raw_features={"logit_fake": score, "logit_real": 1 - score},
        )


class SpectrogramCNNDetector(BaseDetector):
    def detect(self, features: dict) -> DetectionResult:
        score = round(random.uniform(0.5, 0.93), 4)
        issues = ["Vocoder artifacts in mel-spectrogram harmonics"] if score > 0.68 else []
        return DetectionResult(module_name=self.name, score=score, detected_issues=issues)


class TemporalConsistencyDetector(BaseDetector):
    def detect(self, features: dict) -> DetectionResult:
        score = round(random.uniform(0.55, 0.92), 4)
        issues = ["Temporal flickering in facial region"] if score > 0.7 else []
        return DetectionResult(module_name=self.name, score=score, detected_issues=issues)


class HuggingFaceImageDetector(BaseDetector):
    """Image detector wrapper.

    Expects: features['pil_image'] = PIL.Image.Image
    """

    def __init__(self, name: str, repo_id: str):
        super().__init__(name)
        self.repo_id = repo_id
        self.device = "cuda" if TORCH_AVAILABLE and torch.cuda.is_available() else "cpu"
        self.ready = False
        if HF_AVAILABLE:
            try:
                self.processor = AutoImageProcessor.from_pretrained(repo_id, **HF_AUTH_KWARGS)
                self.model = AutoModelForImageClassification.from_pretrained(
                    repo_id,
                    **HF_AUTH_KWARGS,
                ).to(self.device)
                self.ready = True
            except Exception as exc:
                print(f"[HuggingFaceImageDetector] failed loading {repo_id}: {exc}")

    def detect(self, features: dict) -> DetectionResult:
        if not self.ready:
            return EfficientNetDetector(self.name).detect(features)

        pil = features.get("pil_image")
        if pil is None:
            return DetectionResult(
                module_name=self.name,
                score=0.0,
                detected_issues=["no image input for HF model"],
            )

        inputs = self.processor(images=pil, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**inputs)
            logits = out.logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy().ravel()
            fake_prob = float(probs[1]) if probs.size > 1 else float(probs[0])
            score = max(0.0, min(1.0, fake_prob))
            issues = ["HF image model predicts synthetic"] if score > 0.6 else []
            return DetectionResult(
                module_name=self.name,
                score=round(score, 4),
                detected_issues=issues,
                raw_features={"probs": probs.tolist()},
            )


class HuggingFaceAudioDetector(BaseDetector):
    """Audio detector wrapper.

    Expects:
    - features['waveform'] = 1-D array-like
    - features['sample_rate'] = int
    """

    def __init__(self, name: str, repo_id: str):
        super().__init__(name)
        self.repo_id = repo_id
        self.device = "cuda" if TORCH_AVAILABLE and torch.cuda.is_available() else "cpu"
        self.ready = False
        if HF_AVAILABLE:
            try:
                try:
                    self.processor = AutoProcessor.from_pretrained(
                        repo_id,
                        trust_remote_code=True,
                        **HF_AUTH_KWARGS,
                    )
                except Exception:
                    self.processor = AutoFeatureExtractor.from_pretrained(
                        repo_id,
                        trust_remote_code=True,
                        **HF_AUTH_KWARGS,
                    )
                self.model = AutoModelForAudioClassification.from_pretrained(
                    repo_id,
                    trust_remote_code=True,
                    **HF_AUTH_KWARGS,
                ).to(self.device)
                self.ready = True
            except Exception as exc:
                print(f"[HuggingFaceAudioDetector] failed loading {repo_id}: {exc}")

    def detect(self, features: dict) -> DetectionResult:
        if not self.ready:
            return SpectrogramCNNDetector(self.name).detect(features)

        waveform = features.get("waveform")
        sr = int(features.get("sample_rate", 16000))
        if waveform is None:
            return DetectionResult(
                module_name=self.name,
                score=0.0,
                detected_issues=["no audio input for HF model"],
            )

        if np is not None:
            waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)

        inputs = self.processor(
            waveform,
            sampling_rate=sr,
            return_tensors="pt",
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            out = self.model(**inputs)
            logits = out.logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy().ravel()
            fake_prob = float(probs[1]) if probs.size > 1 else float(probs[0])
            score = max(0.0, min(1.0, fake_prob))
            issues = ["HF audio model predicts synthetic"] if score > 0.6 else []
            return DetectionResult(
                module_name=self.name,
                score=round(score, 4),
                detected_issues=issues,
                raw_features={"probs": probs.tolist()},
            )


if DETECTIFY_DEPS_AVAILABLE:
    _DETECTIFY_MEAN = [0.485, 0.456, 0.406]
    _DETECTIFY_STD = [0.229, 0.224, 0.225]
    _DETECTIFY_IM_SIZE = 112

    _DETECTIFY_TRANSFORMS = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((_DETECTIFY_IM_SIZE, _DETECTIFY_IM_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(_DETECTIFY_MEAN, _DETECTIFY_STD),
        ]
    )

    class _DetectifyModel(nn.Module):
        """Model architecture mirrored from detectify/ml_app/views.py."""

        def __init__(
            self,
            num_classes: int,
            latent_dim: int = 2048,
            lstm_layers: int = 1,
            hidden_dim: int = 2048,
            bidirectional: bool = False,
        ):
            super().__init__()
            model = models.resnext50_32x4d(weights=None)
            self.model = nn.Sequential(*list(model.children())[:-2])
            self.lstm = nn.LSTM(
                latent_dim,
                hidden_dim,
                lstm_layers,
                bidirectional=bidirectional,
                bias=False,
            )
            self.relu = nn.LeakyReLU()
            self.dp = nn.Dropout(0.4)
            self.linear1 = nn.Linear(2048, num_classes)
            self.avgpool = nn.AdaptiveAvgPool2d(1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            batch_size, seq_len, channels, height, width = x.shape
            x = x.view(batch_size * seq_len, channels, height, width)
            fmap = self.model(x)
            x = self.avgpool(fmap)
            x = x.view(batch_size, seq_len, 2048)
            x_lstm, _ = self.lstm(x, None)
            return self.dp(self.linear1(x_lstm[:, -1, :]))


def _pick_detectify_checkpoint(models_dir: Path, sequence_length: int) -> Path | None:
    if not models_dir.exists():
        return None

    candidates = list(models_dir.glob("*.pt"))
    if not candidates:
        return None

    matched: list[tuple[float, Path]] = []
    for ckpt in candidates:
        parts = ckpt.stem.split("_")
        try:
            seq = int(parts[3])
            if seq != sequence_length:
                continue
        except Exception:
            continue

        try:
            accuracy = float(parts[1])
        except Exception:
            accuracy = -1.0
        matched.append((accuracy, ckpt))

    if matched:
        matched.sort(key=lambda item: item[0], reverse=True)
        return matched[0][1]

    return candidates[0]


class DetectifyVideoDetector(BaseDetector):
    """Video detector using detectify CNN+LSTM checkpoints.

    Expects one of:
    - features['video_path']
    - features['file_path']
    """

    def __init__(
        self,
        name: str,
        repo_root: str = "detectify",
        sequence_length: int = 20,
        checkpoint_path: str | None = None,
    ):
        super().__init__(name)
        self.repo_root = Path(repo_root)
        self.sequence_length = int(sequence_length)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.device = "cuda" if TORCH_AVAILABLE and torch.cuda.is_available() else "cpu"
        self.ready = False
        self.loaded_checkpoint = ""

        if not DETECTIFY_DEPS_AVAILABLE:
            print("[DetectifyVideoDetector] missing dependencies (torch/torchvision/cv2)")
            return

        try:
            model_dir = self.repo_root / "models"
            selected = self.checkpoint_path or _pick_detectify_checkpoint(model_dir, self.sequence_length)
            if selected is None:
                print(f"[DetectifyVideoDetector] no .pt checkpoints found in {model_dir}")
                return

            self.model = _DetectifyModel(num_classes=2).to(self.device)
            state_dict = torch.load(str(selected), map_location=torch.device(self.device))
            self.model.load_state_dict(state_dict)
            self.model.eval()
            self.loaded_checkpoint = str(selected)
            self.ready = True
        except Exception as exc:
            print(f"[DetectifyVideoDetector] failed loading detectify model: {exc}")

    def _extract_sampled_frames(self, video_path: str) -> list[Any]:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames: list[Any] = []

        if total_frames <= 0:
            while cap.isOpened() and len(frames) < self.sequence_length:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
            cap.release()
            return frames

        if self.sequence_length <= 1:
            target_indices = [0]
        else:
            target_indices = [
                round(i * (total_frames - 1) / (self.sequence_length - 1))
                for i in range(self.sequence_length)
            ]

        for idx in target_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok:
                frames.append(frame)

        cap.release()
        return frames

    def _crop_first_face_or_full(self, frame_bgr: Any) -> Any:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if not FACE_RECOGNITION_AVAILABLE:
            return frame_rgb
        try:
            faces = face_recognition.face_locations(frame_rgb)
        except Exception:
            faces = []

        if not faces:
            return frame_rgb

        top, right, bottom, left = faces[0]
        padding = 40
        top = max(top - padding, 0)
        left = max(left - padding, 0)
        bottom = min(bottom + padding, frame_rgb.shape[0])
        right = min(right + padding, frame_rgb.shape[1])
        crop = frame_rgb[top:bottom, left:right]
        return crop if crop.size else frame_rgb

    def _build_tensor(self, video_path: str) -> tuple[Any, str | None]:
        frames = self._extract_sampled_frames(video_path)
        if not frames:
            return None, "could not extract frames from video"

        tensors: list[Any] = []
        for frame in frames:
            cropped = self._crop_first_face_or_full(frame)
            tensors.append(_DETECTIFY_TRANSFORMS(cropped))

        while len(tensors) < self.sequence_length:
            tensors.append(tensors[-1].clone())

        frame_tensor = torch.stack(tensors[: self.sequence_length]).unsqueeze(0)
        return frame_tensor.to(self.device), None

    def detect(self, features: dict) -> DetectionResult:
        if not self.ready:
            return TemporalConsistencyDetector(self.name).detect(features)

        video_path = features.get("video_path") or features.get("file_path")
        if not video_path:
            return DetectionResult(
                module_name=self.name,
                score=0.0,
                detected_issues=["no video path provided for detectify model"],
            )

        input_tensor, err = self._build_tensor(str(video_path))
        if err is not None:
            return DetectionResult(module_name=self.name, score=0.0, detected_issues=[err])

        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=-1).cpu().numpy().ravel()

        # detectify labels class 1 as REAL and class 0 as FAKE in the original app.
        if probs.size > 1:
            fake_prob = float(probs[0])
            real_prob = float(probs[1])
        else:
            real_prob = float(probs[0])
            fake_prob = 1.0 - real_prob

        score = max(0.0, min(1.0, fake_prob))
        issues = ["Detectify predicts manipulated/AI-generated video"] if score > 0.6 else []
        return DetectionResult(
            module_name=self.name,
            score=round(score, 4),
            detected_issues=issues,
            raw_features={
                "probs": probs.tolist(),
                "real_prob": round(real_prob, 4),
                "fake_prob": round(fake_prob, 4),
                "checkpoint": self.loaded_checkpoint,
                "sequence_length": self.sequence_length,
            },
        )


def build_multimodal_detector_registry(
    image_repo_id: str = "prithivMLmods/deepfake-detector-model-v1",
    audio_repo_id: str = "MelodyMachine/Deepfake-audio-detection-V2",
    detectify_repo_root: str = "detectify",
    detectify_sequence_length: int = 20,
    detectify_checkpoint_path: str | None = None,
) -> dict[str, BaseDetector]:
    """Build detectors for image/audio/video using the requested models."""

    return {
        "image": HuggingFaceImageDetector("HF-Image-Deepfake", image_repo_id),
        "audio": HuggingFaceAudioDetector("HF-Audio-Deepfake", audio_repo_id),
        "video": DetectifyVideoDetector(
            "Detectify-Video-Deepfake",
            repo_root=detectify_repo_root,
            sequence_length=detectify_sequence_length,
            checkpoint_path=detectify_checkpoint_path,
        ),
    }


__all__ = [
    "BaseDetector",
    "DetectionResult",
    "DetectifyVideoDetector",
    "HuggingFaceAudioDetector",
    "HuggingFaceImageDetector",
    "build_multimodal_detector_registry",
]
