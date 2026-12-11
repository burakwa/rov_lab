"""Kamera/video girişi — OpenCV arkasına ince bir OOP katmanı.

- DIP: Hat `FrameSource` soyutlamasına bağlıdır; dosya mı webcam mi bilmez.
- OCP: Yeni kaynak türü = yeni `FrameSource` alt sınıfı.
- Template Method: `frames()` döngüsü tek yerde; alt sınıf yalnızca `read()` yazar.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import Self

import cv2
import numpy as np

from rov_lab.core.config import CameraSourceConfig, resolve_project_path


class CameraOpenError(RuntimeError):
    """Kaynak açılamadığında fırlatılır; üst katman karar verir."""


class FrameSource(ABC):
    """Kare kare okuma sözleşmesi."""

    @abstractmethod
    def read(self) -> np.ndarray | None:
        """Sıradaki kareyi döndür; akış bittiyse None."""

    @abstractmethod
    def release(self) -> None:
        """Dosya/donanım kaynağını serbest bırak."""

    def frames(self) -> Iterator[np.ndarray]:
        """Akış bitene kadar kareleri üret."""
        while (frame := self.read()) is not None:
            yield frame

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.release()


class OpenCVFrameSource(FrameSource):
    """cv2.VideoCapture tabanlı video dosyası/webcam kaynağı."""

    def __init__(self, target: int | str | Path) -> None:
        target_value = str(target) if isinstance(target, Path) else target
        self._capture = cv2.VideoCapture(target_value)
        if not self._capture.isOpened():
            self._capture.release()
            raise CameraOpenError(f"Kamera/video açılamadı: {target}")

    def read(self) -> np.ndarray | None:
        ok, frame = self._capture.read()
        return frame if ok else None

    def release(self) -> None:
        self._capture.release()

    @property
    def native_fps(self) -> float:
        """Kaynağın bildirdiği FPS (özellikle video dosyaları için)."""
        return float(self._capture.get(cv2.CAP_PROP_FPS))


def create_frame_source(
    source: CameraSourceConfig, base_dir: Path | None = None
) -> FrameSource:
    """Config'ten uygun kaynağı üret; göreli video yollarını çözer."""
    if source.type == "camera":
        if isinstance(source.path, int):
            target: int | str = source.path
        else:
            value = source.path.strip()
            target = int(value) if value.isdigit() else (value or 0)
        return OpenCVFrameSource(target)

    path = Path(str(source.path)).expanduser()
    if not path.is_absolute():
        path = (base_dir / path) if base_dir is not None else resolve_project_path(path)
    return OpenCVFrameSource(path)
