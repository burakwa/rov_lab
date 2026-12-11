from rov_lab.core.clock import SystemClock
from rov_lab.core.config import load_config
from rov_lab.core.models import SensorSample, Units


def main() -> None:
    cfg = load_config()
    clock = SystemClock()

    ornek = SensorSample(
        timestamp_monotonic=clock.now_monotonic(),
        timestamp_utc=clock.now_utc(),
        sensor_id="depth_primary",
        value=2.01,
        unit=Units.METER,
        sequence=0,
    )

    print("Konfigürasyon yüklendi ve doğrulandı:")
    print(f"  log klasörü  : {cfg.paths.logs_dir}")
    print(f"  log seviyesi : {cfg.logging.level}")
    print(f"  pressure_hz  : {cfg.sensors.pressure_hz}")
    print(f"  imu_hz       : {cfg.sensors.imu_hz}")
    print("\nAdım 1 tamam — duman testi başarılı.")

    print(f"Konfigürasyon OK (pressure_hz={cfg.sensors.pressure_hz})")
    print(f"Örnek ölçüm : {ornek}")
    print(f"ISO zaman   : {ornek.timestamp_utc_iso}")
    print(f"Bayat mı?   : {ornek.is_stale(clock.now_monotonic(), max_age_s=0.5)}")
    print("\nAdım 2 tamam — veri sözleşmesi çalışıyor.")


if __name__ == "__main__":
    main()
