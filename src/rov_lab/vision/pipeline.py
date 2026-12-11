"""Kare işleme hattı ve perf_counter tabanlı gecikme/FPS ölçümü."""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from rov_lab.vision.preprocess import FrameProcessor


@dataclass(frozen=True)
class FrameMetrics:
    """Tek kare için ölçüm sonucu."""

    processing_ms: float
    instant_fps: float
    average_fps: float


@dataclass(frozen=True)
class ProcessedFrame:
    """İşlenmiş kare ve ölçümleri."""

    frame: np.ndarray
    metrics: FrameMetrics


class FrameTimer:
    """time.perf_counter tabanlı kare süresi/FPS ölçer.

    Sayaç enjekte edilebilir; testler sahte sayaçla deterministik çalışır.
    """

    def __init__(self, now: Callable[[], float] = perf_counter) -> None:
        self._now = now
        self._frame_count = 0
        self._total_s = 0.0

    def start(self) -> float:
        return self._now()

    def stop(self, started_at: float) -> FrameMetrics:
        elapsed_s = max(self._now() - started_at, 0.0)
        self._frame_count += 1
        self._total_s += elapsed_s
        processing_ms = elapsed_s * 1000.0
        instant_fps = (1.0 / elapsed_s) if elapsed_s > 0.0 else 0.0
        average_fps = self._frame_count / self._total_s if self._total_s > 0.0 else 0.0
        return FrameMetrics(
            processing_ms=processing_ms,
            instant_fps=instant_fps,
            average_fps=average_fps,
        )


class VisionPipeline:
    """Kaynak karesini ölçekler, işler ve ölçümlerle birlikte döndürür."""

    def __init__(
        self,
        processor: FrameProcessor,
        timer: FrameTimer | None = None,
        resize: tuple[int, int] | None = None,
    ) -> None:
        if resize is not None and (resize[0] <= 0 or resize[1] <= 0):
            raise ValueError("resize boyutları pozitif olmalı.")
        self._processor = processor
        self._timer = timer or FrameTimer()
        self._resize = resize

    def process(self, frame: np.ndarray) -> ProcessedFrame:
        started = self._timer.start()
        working = frame
        if self._resize is not None:
            working = cv2.resize(frame, self._resize, interpolation=cv2.INTER_AREA)
        processed = self._processor.process(working)
        metrics = self._timer.stop(started)
        return ProcessedFrame(frame=processed, metrics=metrics)
