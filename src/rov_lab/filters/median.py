"""Hareketli medyan filtresi — basınçtaki ani spike'ları temizler.

Tek bir aykırı değer pencerede azınlık kaldığı sürece çıktıya yansımaz.
Pencere dolana kadar mevcut örneklerin medyanı kullanılır; çıktı geciktirilmez.
"""

import statistics
from collections import deque

from rov_lab.core.clock import Clock
from rov_lab.core.models import SensorSample
from rov_lab.filters.base import DEFAULT_MAX_AGE_S, SampleFilter


class MedianFilter(SampleFilter):
    """Tek ve en az 3 uzunlukta kayan pencere medyanı.

    Durum sensor_id başına ayrı tutulur; farklı basınç kanalları karışmaz.
    """

    def __init__(
        self,
        clock: Clock,
        window_size: int = 5,
        max_age_s: float = DEFAULT_MAX_AGE_S,
    ) -> None:
        super().__init__(clock, max_age_s)
        if window_size < 3 or window_size % 2 == 0:
            raise ValueError("window_size tek ve en az 3 olmalı.")
        self._window_size = window_size
        self._windows: dict[str, deque[float]] = {}

    def _filter_value(self, sample: SensorSample) -> float:
        window = self._windows.setdefault(
            sample.sensor_id, deque(maxlen=self._window_size)
        )
        window.append(sample.value)
        return float(statistics.median(window))
