"""Birinci derece alçak geçiren filtre — IMU titreşimini sönümler.

y[n] = alpha·x[n] + (1-alpha)·y[n-1]

alpha küçüldükçe sönüm artar, tepki yavaşlar. İlk örnek olduğu gibi geçer;
böylece filtre sıfırdan başlayıp gerçek değere sıçrama yapmaz.
"""

from rov_lab.core.clock import Clock
from rov_lab.core.models import SensorSample
from rov_lab.filters.base import DEFAULT_MAX_AGE_S, SampleFilter


class LowPassFilter(SampleFilter):
    """EMA tabanlı alçak geçiren filtre.

    Durum sensor_id başına ayrı tutulur; IMU'nun altı ekseni birbirine karışmaz.
    """

    def __init__(
        self,
        clock: Clock,
        alpha: float = 0.2,
        max_age_s: float = DEFAULT_MAX_AGE_S,
    ) -> None:
        super().__init__(clock, max_age_s)
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha (0, 1] aralığında olmalı.")
        self._alpha = alpha
        self._previous: dict[str, float] = {}

    def _filter_value(self, sample: SensorSample) -> float:
        previous = self._previous.get(sample.sensor_id)
        if previous is None:
            value = sample.value
        else:
            value = self._alpha * sample.value + (1.0 - self._alpha) * previous
        self._previous[sample.sensor_id] = value
        return value
