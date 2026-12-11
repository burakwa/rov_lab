from rov_lab.core.config import load_config


def main() -> None:
    cfg = load_config()
    print("Konfigürasyon yüklendi ve doğrulandı:")
    print(f"  log klasörü  : {cfg.paths.logs_dir}")
    print(f"  log seviyesi : {cfg.logging.level}")
    print(f"  pressure_hz  : {cfg.sensors.pressure_hz}")
    print(f"  imu_hz       : {cfg.sensors.imu_hz}")
    print("\nAdım 1 tamam — duman testi başarılı.")


if __name__ == "__main__":
    main()
