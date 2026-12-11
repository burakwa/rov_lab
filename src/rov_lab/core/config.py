"""Konfigürasyon yükleme ve doğrulama.

SRP: Bu modül yalnızca YAML okur ve tipli nesne üretir; iş mantığı içermez.
DIP: Alt katmanlar AppConfig nesnesi alır, ham sözlük ile çalışmaz.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


def _find_config_dir() -> Path:
    """Config klasörünü çalışma dizininden bağımsız bul."""
    for base in Path(__file__).resolve().parents:
        candidate = base / "configs"
        if (candidate / "default.yaml").is_file():
            return candidate
    return Path("configs")


CONFIG_DIR = _find_config_dir()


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


class WorldConfig(BaseModel):
    """Sanal dünyanın fizik sabitleri (Bölüm 3.1)."""

    surface_pressure_pa: float = Field(default=101325.0, gt=0)
    water_density_kg_m3: float = Field(default=1000.0, gt=0)
    gravity_m_s2: float = Field(default=9.80665, gt=0)
    water_temp_c: float = Field(default=18.0, ge=-2, le=40)


class PressureScenario(BaseModel):
    """Sentetik derinlik senaryosu: base + amplitude*sin(2π·t/period)."""

    base_depth_m: float = Field(default=2.0, ge=0)
    amplitude_m: float = Field(default=0.2, ge=0)
    period_s: float = Field(default=60.0, gt=0)


class NoiseConfig(BaseModel):
    """Sensör gürültü sigmaları. 0 = gürültüsüz (testlerde kullanılır)."""

    pressure_sigma_pa: float = Field(default=50.0, ge=0)
    gyro_sigma_rad_s: float = Field(default=0.002, ge=0)
    accel_sigma_m_s2: float = Field(default=0.02, ge=0)
    temperature_sigma_c: float = Field(default=0.05, ge=0)
    battery_sigma_v: float = Field(default=0.01, ge=0)
    battery_sigma_a: float = Field(default=0.05, ge=0)


class BatteryConfig(BaseModel):
    capacity_ah: float = Field(default=18.0, gt=0)
    voltage_full_v: float = Field(default=25.2, gt=0)
    voltage_empty_v: float = Field(default=19.8, gt=0)
    idle_current_a: float = Field(default=1.2, ge=0)


class LeakConfig(BaseModel):
    leak_active: bool = False


class SimulationConfig(BaseModel):
    """simulation.yaml'ın kök nesnesi."""

    world: WorldConfig = WorldConfig()
    pressure: PressureScenario = PressureScenario()
    noise: NoiseConfig = NoiseConfig()
    battery: BatteryConfig = BatteryConfig()
    leak: LeakConfig = LeakConfig()


def load_simulation_config(config_dir: Path = CONFIG_DIR) -> SimulationConfig:
    """simulation.yaml yükler ve doğrular."""
    return SimulationConfig.model_validate(load_yaml(config_dir / "simulation.yaml"))


class CameraSourceConfig(BaseModel):
    """Kamera/video kaynağı — webcam indeksi veya dosya yolu."""

    type: Literal["video", "camera"] = "video"
    path: int | str = "videos/test.mp4"


class CameraPipelineConfig(BaseModel):
    """Kare hattı ayarları."""

    resize_width: int = Field(default=640, gt=0)
    resize_height: int = Field(default=480, gt=0)
    measure_fps: bool = True


class CameraPreprocessConfig(BaseModel):
    """Su altı ön işleme parametreleri."""

    red_gain: float = Field(default=1.5, gt=0)
    clahe_clip_limit: float = Field(default=2.0, gt=0)
    clahe_tile_size: int = Field(default=8, ge=1)


class DetectorConfig(BaseModel):
    """YOLO hedef tespiti ayarları."""

    model: str = Field(default="models/yolo11n.pt", min_length=1)
    confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)


class CameraConfig(BaseModel):
    """camera.yaml'ın kök nesnesi."""

    source: CameraSourceConfig = CameraSourceConfig()
    pipeline: CameraPipelineConfig = CameraPipelineConfig()
    preprocess: CameraPreprocessConfig = CameraPreprocessConfig()
    detection: DetectorConfig = DetectorConfig()


def resolve_project_path(path: str | Path) -> Path:
    """Göreli yolları çalışma dizininden bağımsız olarak proje köküne göre çöz."""
    resolved = Path(path).expanduser()
    if resolved.is_absolute():
        return resolved
    return CONFIG_DIR.parent / resolved


def load_camera_config(config_dir: Path = CONFIG_DIR) -> CameraConfig:
    """camera.yaml yükler ve doğrular."""
    return CameraConfig.model_validate(load_yaml(config_dir / "camera.yaml"))
