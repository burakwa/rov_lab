from rov_lab.core.clock import Clock
from rov_lab.core.config import LeakConfig
from rov_lab.core.models import Units
from rov_lab.sensors.base import Measurement, SensorBase


class LeakSensor(SensorBase):
    def __init__(self, clock: Clock, leak: LeakConfig) -> None:
        super().__init__(clock)
        self._leak_active = leak.leak_active

    def _measure(self) -> tuple[Measurement, ...]:
        value = 1.0 if self._leak_active else 0.0
        return (Measurement("leak_primary", value, Units.RATIO),)
