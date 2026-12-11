import math

from rov_lab.core.clock import FakeClock
from rov_lab.core.config import (
    BatteryConfig,
    LeakConfig,
    NoiseConfig,
    PressureScenario,
    WorldConfig,
)
from rov_lab.sensors.battery import BatterySensor
from rov_lab.sensors.imu import ImuSensor
from rov_lab.sensors.leak import LeakSensor
from rov_lab.sensors.pressure import PressureSensor, pressure_to_depth
from rov_lab.sensors.temperature import TemperatureSensor

# Test sabitleri: gürültüsüz dünya -> kesin fizik değerleri doğrulanabilir
WORLD = WorldConfig()
SABIT_DERINLIK = PressureScenario(base_depth_m=2.0, amplitude_m=0.0, period_s=60.0)
NOISE_YOK = NoiseConfig(
    pressure_sigma_pa=0.0,
    gyro_sigma_rad_s=0.0,
    accel_sigma_m_s2=0.0,
    temperature_sigma_c=0.0,
    battery_sigma_v=0.0,
    battery_sigma_a=0.0,
)


def test_bolum_3_1_ornek_depth_hesabi():
    # Dokümandaki örnek: 121000 Pa, yüzey 101325 Pa, tatlı su -> ~2.01 m
    d = pressure_to_depth(121000.0, 101325.0, 1000.0, 9.80665)
    assert math.isclose(d, 2.007, abs_tol=0.01)


def test_pressure_gurultusuz_geri_kazanim():
    clock = FakeClock()  # t=0 -> sin(0)=0 -> derinlik tam base_depth
    sensor = PressureSensor(clock, WORLD, SABIT_DERINLIK, NOISE_YOK, seed=1)
    (sample,) = sensor.read()
    assert sample.sensor_id == "pressure_primary"
    assert sample.unit == "Pa"
    depth = pressure_to_depth(
        sample.value,
        WORLD.surface_pressure_pa,
        WORLD.water_density_kg_m3,
        WORLD.gravity_m_s2,
    )
    assert math.isclose(depth, 2.0, abs_tol=1e-9)  # gürültüsüz: birebir geri kazanım


def test_ayni_seed_ayni_sonuc():
    # Tekrarlanabilirlik: simülasyonun en önemli özelliği
    s1 = PressureSensor(
        FakeClock(), WORLD, SABIT_DERINLIK, NoiseConfig(pressure_sigma_pa=50.0), seed=7
    )
    s2 = PressureSensor(
        FakeClock(), WORLD, SABIT_DERINLIK, NoiseConfig(pressure_sigma_pa=50.0), seed=7
    )
    assert s1.read()[0].value == s2.read()[0].value


def test_sequence_frame_basina_artar():
    sensor = PressureSensor(FakeClock(), WORLD, SABIT_DERINLIK, NOISE_YOK)
    assert sensor.read()[0].sequence == 0
    assert sensor.read()[0].sequence == 1


def test_imu_6_eksen_ve_ortak_frame():
    sensor = ImuSensor(FakeClock(), NOISE_YOK)
    samples = sensor.read()
    assert len(samples) == 6
    assert len({s.sequence for s in samples}) == 1  # tek frame
    assert "imu_gyro_z" in {s.sensor_id for s in samples}
    az = next(s for s in samples if s.sensor_id == "imu_accel_z")
    assert math.isclose(az.value, WORLD.gravity_m_s2, abs_tol=1e-9)  # +1g
    gyro = [s for s in samples if s.sensor_id.startswith("imu_gyro")]
    assert all(s.unit == "rad/s" for s in gyro)


def test_temperature_gurultusuz():
    s = TemperatureSensor(FakeClock(), NOISE_YOK, base_temp_c=18.0).read()[0]
    assert math.isclose(s.value, 18.0, abs_tol=1e-9)
    assert s.unit == "C"


def test_battery_kanallari():
    samples = BatterySensor(FakeClock(), BatteryConfig(), NOISE_YOK).read()
    assert {s.sensor_id for s in samples} == {"battery_voltage", "battery_current"}
    volt = next(s for s in samples if s.sensor_id == "battery_voltage")
    assert math.isclose(volt.value, 25.2, abs_tol=1e-9)


def test_leak_kuru_ve_aktif():
    dry = LeakSensor(FakeClock(), LeakConfig(leak_active=False)).read()[0]
    wet = LeakSensor(FakeClock(), LeakConfig(leak_active=True)).read()[0]
    assert (dry.value, wet.value) == (0.0, 1.0)
    assert dry.unit == "ratio"
