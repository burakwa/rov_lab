from pathlib import Path

import pytest
from pydantic import ValidationError

from rov_lab.core.config import (
    CameraPreprocessConfig,
    DetectorConfig,
    SensorRatesConfig,
    load_camera_config,
    load_config,
    load_simulation_config,
    resolve_project_path,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_default_yaml_yuklenir():
    cfg = load_config(CONFIG_DIR)
    assert cfg.sensors.pressure_hz > 0
    assert cfg.sensors.imu_hz > cfg.sensors.pressure_hz  # doküman: IMU daha hızlı


def test_negatif_freklans_reddedilir():
    # pydantic validasyonu kural dışı değerleri en başta engeller
    with pytest.raises(ValidationError):
        SensorRatesConfig(pressure_hz=-1)


def test_simulation_yaml_yuklenir():
    sim = load_simulation_config(CONFIG_DIR)
    assert sim.world.gravity_m_s2 > 0
    assert sim.battery.voltage_full_v > sim.battery.voltage_empty_v


def test_varsayilan_config_calisma_dizininden_bagimsiz(tmp_path, monkeypatch):
    # Başka bir klasörden çalıştırılsa bile varsayılan config bulunmalı.
    monkeypatch.chdir(tmp_path)
    cfg = load_config()
    assert cfg.sensors.pressure_hz > 0


def test_camera_yaml_yuklenir():
    cfg = load_camera_config(CONFIG_DIR)
    assert cfg.source.type in {"video", "camera"}
    assert cfg.pipeline.resize_width > 0
    assert cfg.preprocess.red_gain > 0


def test_negatif_red_gain_reddedilir():
    with pytest.raises(ValidationError):
        CameraPreprocessConfig(red_gain=-1)


def test_detector_yaml_yuklenir():
    cfg = load_camera_config(CONFIG_DIR)
    assert cfg.detection.model.endswith(".pt")
    assert 0.0 <= cfg.detection.confidence_threshold <= 1.0


def test_gecersiz_detector_confidence_reddedilir():
    with pytest.raises(ValidationError):
        DetectorConfig(confidence_threshold=1.5)


def test_goreli_model_yolu_proje_kokune_gore_cozulur():
    resolved = resolve_project_path("models/yolo11n.pt")
    assert resolved == CONFIG_DIR.parent / "models" / "yolo11n.pt"


def test_mutlak_model_yolu_degistirilmez(tmp_path):
    absolute = tmp_path / "model.pt"
    assert resolve_project_path(absolute) == absolute
