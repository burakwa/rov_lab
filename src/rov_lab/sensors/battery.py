from rov_lab.core.clock import Clock
from rov_lab.core.config import BatteryConfig, NoiseConfig
from rov_lab.core.models import Units
from rov_lab.sensors.base import Measurement, SensorBase
from rov_lab.sensors.simulator import GaussianNoise


class BatterySensor(SensorBase):
    def __init__(
        self,
        clock: Clock,
        battery: BatteryConfig,
        noise: NoiseConfig,
        seed: int | None = None,
    ) -> None:
        super().__init__(clock)
        self._cfg = battery
        self._v_noise = GaussianNoise(noise.battery_sigma_v, seed)
        self._a_noise = GaussianNoise(
            noise.battery_sigma_a, None if seed is None else seed + 2
        )

    def _measure(self) -> tuple[Measurement, ...]:
        voltage = self._cfg.voltage_full_v + self._v_noise.sample()
        current = self._cfg.idle_current_a + self._a_noise.sample()
        return (
            Measurement("battery_voltage", voltage, Units.VOLT),
            Measurement("battery_current", current, Units.AMPERE),
        )
