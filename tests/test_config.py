from pathlib import Path

import pytest
from pydantic import ValidationError

from rov_lab.core.config import SensorRatesConfig, load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_default_yaml_yuklenir():
    cfg = load_config(CONFIG_DIR)
    assert cfg.sensors.pressure_hz > 0
    assert cfg.sensors.imu_hz > cfg.sensors.pressure_hz  # doküman: IMU daha hızlı


def test_negatif_freklans_reddedilir():
    # pydantic validasyonu kural dışı değerleri en başta engeller
    with pytest.raises(ValidationError):
        SensorRatesConfig(pressure_hz=-1)
