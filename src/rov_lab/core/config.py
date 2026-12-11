"""Konfigürasyon yükleme ve doğrulama.

SRP: Bu modül yalnızca YAML okur ve tipli nesne üretir; iş mantığı içermez.
DIP: Alt katmanlar AppConfig nesnesi alır, ham sözlük ile çalışmaz.
"""

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

CONFIG_DIR = Path("configs")


class PathsConfig(BaseModel):
    """Veri ve log klasörleri."""

    data_dir: Path = Path("data")
    logs_dir: Path = Path("logs")


class LoggingConfig(BaseModel):
    """Log ayarları."""

    level: str = "INFO"
    csv_flush_every: int = Field(default=5, ge=1)


class SensorRatesConfig(BaseModel):
    """Sensör örnekleme frekansları (Hz) — Bölüm 3 tablosunun kod karşılığı."""

    pressure_hz: float = Field(default=20.0, gt=0)
    imu_hz: float = Field(default=100.0, gt=0)
    temperature_hz: float = Field(default=1.0, gt=0)
    battery_hz: float = Field(default=5.0, gt=0)
    leak_hz: float = Field(default=10.0, gt=0)


class AppConfig(BaseModel):
    """Uygulamanın kök konfigürasyon nesnesi."""

    paths: PathsConfig = PathsConfig()
    logging: LoggingConfig = LoggingConfig()
    sensors: SensorRatesConfig = SensorRatesConfig()


def load_yaml(path: Path) -> dict:
    """YAML dosyasını sözlük olarak okur (doğrulama yapmaz)."""
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(config_dir: Path = CONFIG_DIR) -> AppConfig:
    """default.yaml yükler, tipli nesneye doğrulayarak çevirir."""
    return AppConfig.model_validate(load_yaml(config_dir / "default.yaml"))
