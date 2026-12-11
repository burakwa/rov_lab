from rov_lab.core.clock import Clock
from rov_lab.core.config import NoiseConfig
from rov_lab.core.models import Units
from rov_lab.sensors.base import Measurement, SensorBase
from rov_lab.sensors.simulator import GaussianNoise


class ImuSensor(SensorBase):
    def __init__(
        self,
        clock: Clock,
        noise: NoiseConfig,
        gravity_m_s2: float = 9.80665,
        seed: int | None = None,
    ) -> None:
        super().__init__(clock)
        self._gravity = gravity_m_s2
        # gyro ve accel bağımsız diziler akıtsın: accel'e seed+1 veriyoruz
        self._gyro_noise = GaussianNoise(noise.gyro_sigma_rad_s, seed)
        seed_accel = None if seed is None else seed + 1
        self._accel_noise = GaussianNoise(noise.accel_sigma_m_s2, seed_accel)

    def _measure(self) -> tuple[Measurement, ...]:
        return (
            Measurement("imu_gyro_x", self._gyro_noise.sample(), Units.RAD_PER_S),
            Measurement("imu_gyro_y", self._gyro_noise.sample(), Units.RAD_PER_S),
            Measurement("imu_gyro_z", self._gyro_noise.sample(), Units.RAD_PER_S),
            Measurement("imu_accel_x", self._accel_noise.sample(), Units.M_PER_S2),
            Measurement("imu_accel_y", self._accel_noise.sample(), Units.M_PER_S2),
            Measurement(
                "imu_accel_z",
                self._gravity + self._accel_noise.sample(),
                Units.M_PER_S2,
            ),
        )
