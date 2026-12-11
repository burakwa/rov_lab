import pytest

from rov_lab.core.clock import FakeClock, SystemClock


def test_fake_clock_ilerletilir():
    clock = FakeClock()
    assert clock.now_monotonic() == 0.0
    clock.advance(1.5)
    clock.advance(0.5)
    assert clock.now_monotonic() == 2.0


def test_fake_clock_geriye_alinamaz():
    clock = FakeClock()
    with pytest.raises(ValueError):
        clock.advance(-1)


def test_system_clock_monotonic_azalmaz():
    clock = SystemClock()
    assert clock.now_monotonic() <= clock.now_monotonic()


def test_fake_clock_utc_monotonic_ile_tutarli():
    clock = FakeClock()
    clock.advance(10)
    dt = clock.now_utc()
    assert dt.utcoffset().total_seconds() == 0  # UTC
    assert dt.year == 2026  # başlangıç + 10 saniye ileride
