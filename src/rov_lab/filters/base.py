"""SensorSample filtre hattının ortak iskeleti.

- SRP: Alt sınıflar yalnızca filtre algoritmasından sorumlu.
- OCP: Yeni filtre = yeni alt sınıf; hat kodu değişmez.
- Template Method: Bayatlık kontrolü, metadata koruma ve son örnek takibi
  tek noktada yapılır.
- DIP: Clock dışarıdan enjekte edilir; filtre kendi saatini üretmez.
"""

from abc import ABC, abstractmethod
from dataclasses import replace

from rov_lab.core.clock import Clock
from rov_lab.core.models import SensorSample

DEFAULT_MAX_AGE_S = 1.0


class SampleFilter(ABC):
    """Ham SensorSample -> temiz SensorSample sözleşmesi.

    Bayat örnek asla filtrelenmez: `valid=False` olarak işaretlenir ve
    filtre durumuna karışmaz. Böylece sistem eski veriyi "yeni veri" sanmaz.
    """

    def __init__(self, clock: Clock, max_age_s: float = DEFAULT_MAX_AGE_S) -> None:
        if max_age_s <= 0:
            raise ValueError("max_age_s pozitif olmalı.")
        self._clock = clock
        self._max_age_s = max_age_s
        self._last_output: dict[str, SensorSample] = {}

    @abstractmethod
    def _filter_value(self, sample: SensorSample) -> float:
        """Taze ve geçerli örneğin filtrelenmiş değerini üret."""

    def process(self, sample: SensorSample) -> SensorSample:
        """Örneği bayatlık kontrolünden geçirip filtreler."""
        if not sample.valid:
            # Kaynağın işaretlediği bozuk veri filtre durumuna hiç girmesin.
            return sample
        if sample.is_stale(self._clock.now_monotonic(), self._max_age_s):
            # Bayat veri yeni veri gibi dönmemeli; değeri de durumu da kirletmemeli.
            return replace(sample, valid=False)

        filtered = replace(sample, value=self._filter_value(sample))
        self._last_output[sample.sensor_id] = filtered
        return filtered

    def latest(self, sensor_id: str) -> SensorSample | None:
        """Son filtrelenmiş örneği yaşına göre doğrulayarak döndürür.

        Sensörden yeni örnek gelmezse zaman ilerler ve son örnek bayatlar;
        bu durumda `valid=False` işaretli kopya döner. Hiç örnek yoksa None.
        """
        sample = self._last_output.get(sensor_id)
        if sample is None:
            return None
        if sample.is_stale(self._clock.now_monotonic(), self._max_age_s):
            return replace(sample, valid=False)
        return sample
