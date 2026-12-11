from rov_lab.core.clock import Clock
from rov_lab.core.config import NoiseConfig
from rov_lab.core.models import Units
from rov_lab.sensors.base import Measurement, SensorBase
from rov_lab.sensors.simulator import GaussianNoise


class TemperatureSensor(SensorBase):
    def __init__(
        self,
        clock: Clock,
        noise: NoiseConfig,
        base_temp_c: float = 18.0,
        seed: int | None = None,
    ) -> None:
        super().__init__(clock)
        self._base = base_temp_c
        self._noise = GaussianNoise(noise.temperature_sigma_c, seed)

    def _measure(self) -> tuple[Measurement, ...]:
        return (
            Measurement(
                "temperature_primary", self._base + self._noise.sample(), Units.CELSIUS
            ),
        )
