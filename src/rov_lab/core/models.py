import math
from dataclasses import dataclass
from datetime import datetime, timedelta


class Units:
    """Birim sabitleri — birim bilgisi opsiyonel değildir."""

    METER = "m"
    PASCAL = "Pa"
    RAD_PER_S = "rad/s"
    M_PER_S2 = "m/s^2"
    CELSIUS = "C"
    VOLT = "V"
    AMPERE = "A"
    RATIO = "ratio"  # 0..1, örn. sızıntı: 0.0 kuru, 1.0 sızıntı


@dataclass(frozen=True)
class SensorSample:
    """Tek bir sensör ölçümü. Değişmez (immutable) değer nesnesi."""

    timestamp_monotonic: float  # gecikme/sıralama/rate hesabı için
    timestamp_utc: datetime  # cihazlar arası karşılaştırma için (tz-aware UTC)
    sensor_id: str  # örn. "depth_primary", "imu_0"
    value: float  # ölçüm değeri
    unit: str  # Units sabitlerinden biri
    sequence: int  # örnek sırası — veri kaybı/atlamaları buradan anlaşılır
    valid: bool = True  # checksum hatalı/bayat veri işaretçisi

    def __post_init__(self) -> None:
        # Naif datetime en klasik saat hatalarının kaynağıdır -> en başta reddet.
        if self.timestamp_utc.tzinfo is None:
            raise ValueError("timestamp_utc saat dilimi bilgili olmalı (tz-aware).")
        if self.timestamp_utc.utcoffset() != timedelta(0):
            raise ValueError(
                "timestamp_utc her zaman UTC saklamalı; yerel saat gösterimde çevrilir."
            )
        if self.timestamp_monotonic < 0:
            raise ValueError("timestamp_monotonic negatif olamaz.")
        if not self.sensor_id:
            raise ValueError("sensor_id boş olamaz.")
        if not self.unit:
            raise ValueError(
                "unit boş olamaz — birimsiz veri kontrol yazılımını bozar."
            )
        if not math.isfinite(self.value):
            raise ValueError(
                "value sonlu (finite) bir sayı olmalı; NaN/inf akışa girmesin."
            )
        if self.sequence < 0:
            raise ValueError("sequence negatif olamaz.")

    def age_s(self, now_monotonic: float) -> float:
        """Örneğin yaşı (saniye)."""
        return now_monotonic - self.timestamp_monotonic

    def is_stale(self, now_monotonic: float, max_age_s: float) -> bool:
        """Veri bayat mı? (Bölüm 3.2: bayat veriyi kullanma kuralı)"""
        return self.age_s(now_monotonic) > max_age_s

    @property
    def timestamp_utc_iso(self) -> str:
        """Log/dashboard için ISO 8601 gösterimi."""
        return self.timestamp_utc.isoformat()


@dataclass(frozen=True)
class BoundingBox:
    """Ekran boyutundan bağımsız, normalize edilmiş tespit kutusu.

    Merkez ve boyutlar 0.0-1.0 aralığında saklanır. Otopilot "500. piksel"
    yerine "ekranın ortası (0.5, 0.5)" gibi oransal konum tüketir.
    """

    x_center: float
    y_center: float
    width: float
    height: float

    def __post_init__(self) -> None:
        for name, value in (
            ("x_center", self.x_center),
            ("y_center", self.y_center),
            ("width", self.width),
            ("height", self.height),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{name} sonlu (finite) olmalı.")
        if not 0.0 <= self.x_center <= 1.0:
            raise ValueError("x_center 0.0 ile 1.0 arasında olmalı.")
        if not 0.0 <= self.y_center <= 1.0:
            raise ValueError("y_center 0.0 ile 1.0 arasında olmalı.")
        if not 0.0 < self.width <= 1.0:
            raise ValueError("width 0.0'dan büyük, 1.0'dan küçük/eşit olmalı.")
        if not 0.0 < self.height <= 1.0:
            raise ValueError("height 0.0'dan büyük, 1.0'dan küçük/eşit olmalı.")

    @property
    def center(self) -> tuple[float, float]:
        """Otopilotun kullanacağı normalize merkez koordinatları."""
        return self.x_center, self.y_center

    @classmethod
    def from_xyxy(
        cls,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        frame_width: int,
        frame_height: int,
    ) -> "BoundingBox":
        """Piksel cinsinden sol-üst/sağ-alt köşeleri normalize kutuya çevir."""
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Kare boyutları pozitif olmalı.")
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            raise ValueError("Kutu koordinatları sonlu (finite) olmalı.")
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Kutu genişliği ve yüksekliği pozitif olmalı.")
        return cls(
            x_center=(x1 + x2) / 2.0 / frame_width,
            y_center=(y1 + y2) / 2.0 / frame_height,
            width=(x2 - x1) / frame_width,
            height=(y2 - y1) / frame_height,
        )

    def to_xyxy_pixels(
        self, frame_width: int, frame_height: int
    ) -> tuple[float, float, float, float]:
        """Normalize kutuyu çizim için tekrar piksel koordinatlarına çevir."""
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Kare boyutları pozitif olmalı.")
        half_width = self.width * frame_width / 2.0
        half_height = self.height * frame_height / 2.0
        x_center = self.x_center * frame_width
        y_center = self.y_center * frame_height
        return (
            x_center - half_width,
            y_center - half_height,
            x_center + half_width,
            y_center + half_height,
        )


@dataclass(frozen=True)
class Detection:
    """Tek bir nesne tespiti. Değişmez (immutable) değer nesnesi.

    `bbox` tüm alanları 0.0-1.0 aralığında normalize edilmiş kutudur;
    `timestamp` ise tz-aware UTC zamandır.
    """

    class_name: str
    confidence: float
    bbox: BoundingBox
    timestamp: datetime

    def __post_init__(self) -> None:
        if not self.class_name or not self.class_name.strip():
            raise ValueError("class_name boş olamaz.")
        if not math.isfinite(self.confidence):
            raise ValueError("confidence sonlu (finite) olmalı.")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence 0.0 ile 1.0 arasında olmalı.")
        if self.timestamp.tzinfo is None:
            raise ValueError("timestamp saat dilimi bilgili olmalı (tz-aware).")
        if self.timestamp.utcoffset() != timedelta(0):
            raise ValueError("timestamp her zaman UTC olmalı.")
