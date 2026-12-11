"""Sensör soyutlaması — sistemin OCP/LSP merkezi.

- DIP: Üst katmanlar SensorBase tipine bağımlı; sanal mı gerçek sürücü mü bilmez.
- OCP: Yeni sensör = yeni alt sınıf; mevcut kod değişmez.
- Template Method: read() zaman/sequence kitaplığını tek yerde yapar;
  alt sınıflar yalnızca ölçüm mantığını (_measure) yazar.
- Bir okuma (frame) birden fazla örnek üretebilir (IMU = 6 eksen);
  sequence frame'e ortaktır — veri kaybı frame bazında yakalanır.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import NamedTuple

from rov_lab.core.clock import Clock
from rov_lab.core.models import SensorSample


class Measurement(NamedTuple):
    """Tek bir kanal ölçümü: tam sensor_id + değer + birim."""

    sensor_id: str
    value: float
    unit: str


class SensorBase(ABC):
    """Tüm sensörlerin (sanal ve gelecekte gerçek) ortak sözleşmesi."""

    def __init__(self, clock: Clock) -> None:
        self._clock = clock  # DIP: saat dışarıdan enjekte edilir
        self._frame = 0  # sequence: her okumada bir artar

    @abstractmethod
    def _measure(self) -> Sequence[Measurement]:
        """Ölçüm mantığı — alt sınıf doldurur."""

    def read(self) -> tuple[SensorSample, ...]:
        """Şablon metot: damga + sıra kitaplığı tek noktada."""
        t_mono = self._clock.now_monotonic()
        t_utc = self._clock.now_utc()
        frame = self._frame
        self._frame += 1

        return tuple(
            SensorSample(
                timestamp_monotonic=t_mono,
                timestamp_utc=t_utc,
                sensor_id=m.sensor_id,
                value=m.value,
                unit=m.unit,
                sequence=frame,
            )
            for m in self._measure()
        )

    @property
    def frame_count(self) -> int:
        """Şu ana kadar kaç frame okundu."""
        return self._frame
