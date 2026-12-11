import time
from abc import ABC, abstractmethod
from datetime import UTC, datetime, timedelta


class Clock(ABC):
    """Zamanın tek sorumlusu. Tüketen modüller başka saate dokunmaz."""

    @abstractmethod
    def now_monotonic(self) -> float:
        """Saniye cinsinden tekdüze zaman."""

    @abstractmethod
    def now_utc(self) -> datetime:
        """Saat dilimi bilgili UTC zaman."""


class SystemClock(Clock):
    """Gerçek sistem saati (üretim/çalıştırma için)."""

    def now_monotonic(self) -> float:
        return time.monotonic()

    def now_utc(self) -> datetime:
        return datetime.now(UTC)


class FakeClock(Clock):
    """Test saati: elle ilerletilir, tamamen deterministik (LSP: SystemClock yerine geçer)."""

    def __init__(self, start_monotonic: float = 0.0) -> None:
        self._t = start_monotonic
        self._start_utc = datetime(2026, 12, 11, 8, 30, 0, tzinfo=UTC)

    def now_monotonic(self) -> float:
        return self._t

    def now_utc(self) -> datetime:
        # monotonic ilerledikçe UTC de aynı oranda ilerlesin (tutarlılık)
        return self._start_utc + timedelta(seconds=self._t)

    def advance(self, seconds: float) -> None:
        """Saati elle ilerlet — testlerde sleep() yerine geçer."""
        if seconds < 0:
            raise ValueError("Saati geriye alamazsın.")
        self._t += seconds
