import sys

from rov_lab.core.clock import SystemClock
from rov_lab.core.config import load_config, load_simulation_config
from rov_lab.filters import LowPassFilter, MedianFilter
from rov_lab.sensors.base import SensorBase
from rov_lab.sensors.battery import BatterySensor
from rov_lab.sensors.imu import ImuSensor
from rov_lab.sensors.leak import LeakSensor
from rov_lab.sensors.pressure import PressureSensor, pressure_to_depth
from rov_lab.sensors.temperature import TemperatureSensor


def _configure_console() -> None:
    """Farklı kod sayfalarında Unicode çıktısı UnicodeEncodeError vermesin."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    _configure_console()
    load_config()  # default.yaml'ı doğrula (yan etki: eksik/bozuk config erken patlar)
    sim = load_simulation_config()
    clock = SystemClock()

    # DIP: hepsi SensorBase — döngü somut tipleri bilmez
    sensors: list[SensorBase] = [
        PressureSensor(clock, sim.world, sim.pressure, sim.noise, seed=42),
        ImuSensor(clock, sim.noise, gravity_m_s2=sim.world.gravity_m_s2, seed=42),
        TemperatureSensor(
            clock, sim.noise, base_temp_c=sim.world.water_temp_c, seed=42
        ),
        BatterySensor(clock, sim.battery, sim.noise, seed=42),
        LeakSensor(clock, sim.leak),
    ]

    print("Sanal sensörler ilk okumalarını yapıyor (frame 0):")
    for sensor in sensors:
        for sample in sensor.read():
            print(
                f"  {sample.sensor_id:<22} {sample.value:12.3f} {sample.unit:<7} seq={sample.sequence}"
            )

    # Adım 4: ham -> temiz hat. Filtreler Clock ile bayatlığı da denetler.
    pressure_filter = MedianFilter(clock, window_size=5)
    imu_filter = LowPassFilter(clock, alpha=0.2)

    print("\nFiltre hattı (ham -> temiz):")
    raw_pressure = sensors[0].read()[0]
    clean_pressure = pressure_filter.process(raw_pressure)
    print(
        f"  {raw_pressure.sensor_id:<22} {raw_pressure.value:10.2f} -> "
        f"{clean_pressure.value:10.2f} {clean_pressure.unit} "
        f"valid={clean_pressure.valid}"
    )
    for raw in sensors[1].read():
        clean = imu_filter.process(raw)
        print(
            f"  {raw.sensor_id:<22} {raw.value:10.3f} -> "
            f"{clean.value:10.3f} {clean.unit} valid={clean.valid}"
        )

    # Bölüm 3.1 canlı demo: temiz basınçtan derinlik türetme
    p = clean_pressure.value
    depth = pressure_to_depth(
        p,
        sim.world.surface_pressure_pa,
        sim.world.water_density_kg_m3,
        sim.world.gravity_m_s2,
    )
    print(f"\nBasınç {p:.1f} Pa -> derinlik ~ {depth:.2f} m")
    print("\nAdım 4 tamam — filtreler ham veriyi temizliyor.")


if __name__ == "__main__":
    main()
