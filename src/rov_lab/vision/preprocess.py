"""Su altı karelerinde renk düzeltme ve CLAHE kontrast artırma.

SRP: Bu modül yalnızca kare iyileştirmeden sorumlu; okuma ve ölçüm ayrı sınıflarda.
OCP: Yeni bir ön işleme adımı `FrameProcessor` alt sınıfı olarak eklenir.
"""

from abc import ABC, abstractmethod

import cv2
import numpy as np


class FrameProcessor(ABC):
    """Kare -> kare dönüşümü sözleşmesi."""

    @abstractmethod
    def process(self, frame: np.ndarray) -> np.ndarray:
        """Girişi bozmadan işlenmiş yeni kare döndür."""


class UnderwaterPreprocessor(FrameProcessor):
    """Kırmızı kanalı güçlendirir, LAB parlaklık kanalına CLAHE uygular.

    Su altında kırmızı dalga boyu en hızlı sönümlenir; bu yüzden görüntü
    mavi/yeşile çalar. Kırmızı kazancı bunu dengeler. CLAHE ise yalnızca
    parlaklık kanalına uygulanır; renk tonları bozulmadan yerel kontrast artar.
    """

    def __init__(
        self,
        red_gain: float = 1.5,
        clip_limit: float = 2.0,
        tile_grid_size: int = 8,
    ) -> None:
        if red_gain <= 0:
            raise ValueError("red_gain pozitif olmalı.")
        if clip_limit <= 0:
            raise ValueError("clip_limit pozitif olmalı.")
        if tile_grid_size < 1:
            raise ValueError("tile_grid_size en az 1 olmalı.")
        self._red_gain = red_gain
        self._clahe = cv2.createCLAHE(
            clipLimit=clip_limit, tileGridSize=(tile_grid_size, tile_grid_size)
        )

    @staticmethod
    def _validate(frame: np.ndarray) -> None:
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Kare BGR formatında (H, W, 3) olmalı.")
        if frame.size == 0:
            raise ValueError("Kare boş olamaz.")

    def correct_color(self, frame: np.ndarray) -> np.ndarray:
        """Kırmızı kanalı çarparak su altı mavi baskısını dengeler."""
        self._validate(frame)
        boosted = frame.astype(np.float32)
        boosted[..., 2] *= self._red_gain
        return np.clip(boosted, 0.0, 255.0).astype(np.uint8)

    def enhance_contrast(self, frame: np.ndarray) -> np.ndarray:
        """CLAHE'yi yalnızca parlaklık (L) kanalına uygular."""
        self._validate(frame)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lightness, a, b = cv2.split(lab)
        equalized = self._clahe.apply(lightness)
        return cv2.cvtColor(cv2.merge((equalized, a, b)), cv2.COLOR_LAB2BGR)

    def process(self, frame: np.ndarray) -> np.ndarray:
        self._validate(frame)
        corrected = self.correct_color(frame)
        return self.enhance_contrast(corrected)
