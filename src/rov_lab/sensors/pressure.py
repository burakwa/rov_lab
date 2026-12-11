from rov_lab.core.clock import Clock
from rov_lab.core.config import NoiseConfig, PressureScenario, WorldConfig
from rov_lab.core.models import Units
from rov_lab.sensors.base import Measurement, SensorBase
from rov_lab.sensors.simulator import GaussianNoise, SineSignal


def pressure_to_depth(
    pressure_pa: float,
    surface_pressure_pa: float,
    water_density_kg_m3: float,
    gravity_m_s2: float,
) -> float:
    """Bölüm 3.1 formülü. Saf fonksiyon — yan etkisiz, doğrudan test edilir."""
    return (pressure_pa - surface_pressure_pa) / (water_density_kg_m3 * gravity_m_s2)


class PressureSensor(SensorBase):
    """I2C basınç sensörünün sentetik karşılığı."""

    def __init__(
        self,
        clock: Clock,
        world: WorldConfig,
        scenario: PressureScenario,
        noise: NoiseConfig,
        seed: int | None = None,
    ) -> None:
        super().__init__(clock)
        self._world = world
        self._depth_signal = SineSignal(
            scenario.base_depth_m, scenario.amplitude_m, scenario.period_s
        )
        self._noise = GaussianNoise(noise.pressure_sigma_pa, seed)

    def _measure(self) -> tuple[Measurement, ...]:
        depth_true = self._depth_signal.value_at(self._clock.now_monotonic())
        p_true = self._world.surface_pressure_pa + (
            self._world.water_density_kg_m3 * self._world.gravity_m_s2 * depth_true
        )
        p_measured = p_true + self._noise.sample()
        return (Measurement("pressure_primary", p_measured, Units.PASCAL),)
