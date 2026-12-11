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
