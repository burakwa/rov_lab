import numpy as np


class SineSignal:
    """base + amplitude·sin(2π·t/period) — planlı dalış/çıkma senaryoları."""

    def __init__(self, base: float, amplitude: float, period_s: float) -> None:
        if period_s <= 0:
            raise ValueError("period_s pozitif olmalı.")
        self._base = base
        self._amp = amplitude
        self._period = period_s

    def value_at(self, t_monotonic: float) -> float:
        return self._base + self._amp * float(
            np.sin(2.0 * np.pi * t_monotonic / self._period)
        )


class GaussianNoise:
    """Sensör gürültüsü. Seed verilirse üretim tekrarlanabilir."""

    def __init__(self, sigma: float, seed: int | None = None) -> None:
        if sigma < 0:
            raise ValueError("sigma negatif olamaz.")
        self._sigma = sigma
        self._rng = np.random.default_rng(seed)

    def sample(self) -> float:
        return float(self._rng.normal(0.0, self._sigma))
