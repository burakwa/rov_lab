"""YOLO tabanlı hedef tespiti.

- DIP: Hat `Detector` soyutlamasına bağlıdır; Ultralytics detayı burada kalır.
- SRP: Bu modül yalnızca kare -> `Detection` dönüşümünden sorumludur.
- OCP: Farklı bir model/backend yeni `Detector` alt sınıfıyla eklenir.
- Test edilebilirlik: Model ve Clock enjekte edilebilir; ağır YOLO yüklemesi
  testlerde atlanır.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from rov_lab.core.clock import Clock
from rov_lab.core.config import resolve_project_path
from rov_lab.core.models import BoundingBox, Detection


class Detector(ABC):
    """Kare -> tespit listesi sözleşmesi."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Karedeki nesneleri normalize kutularla döndür."""


class YoloPredictor(Protocol):
    """Ultralytics YOLO'nun testlerde taklit edilebilen minimal yüzeyi."""

    def predict(self, source: np.ndarray, conf: float, verbose: bool) -> list[Any]: ...


class YoloDetector(Detector):
    """Ultralytics YOLO modeliyle nesne tespiti yapan `Detector`."""

    def __init__(
        self,
        clock: Clock,
        model_path: str | Path = "yolo11n.pt",
        confidence_threshold: float = 0.25,
        model: YoloPredictor | None = None,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold 0.0 ile 1.0 arasında olmalı.")
        self._clock = clock
        self._confidence_threshold = confidence_threshold
        if model is None:
            # Ağır torch/ultralytics yüklemesi yalnızca gerçek model gerekince yapılır.
            from ultralytics import YOLO

            model = YOLO(str(resolve_project_path(model_path)))
        self._model = model

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """YOLO çıktısını normalize edilmiş `Detection` listesine çevir."""
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame HxWx3 BGR ndarray olmalı.")
        height, width = frame.shape[:2]
        if height <= 0 or width <= 0:
            raise ValueError("Kare boyutları pozitif olmalı.")

        timestamp = self._clock.now_utc()
        detections: list[Detection] = []
        for result in self._model.predict(
            frame, conf=self._confidence_threshold, verbose=False
        ):
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                confidence = float(box.conf[0])
                if confidence < self._confidence_threshold:
                    continue
                class_id = int(box.cls[0])
                class_name = str(result.names[class_id])
                x1, y1, x2, y2 = (float(value) for value in box.xyxy[0])
                detections.append(
                    Detection(
                        class_name=class_name,
                        confidence=confidence,
                        bbox=BoundingBox.from_xyxy(x1, y1, x2, y2, width, height),
                        timestamp=timestamp,
                    )
                )
        return detections
