import dataclasses
from datetime import UTC, datetime, timedelta, timezone

import pytest

from rov_lab.core.models import SensorSample, Units


def make_sample(**kwargs) -> SensorSample:
    """Geçerli bir örnek üret; testler yalnızca ilgilendiği alanı ezer."""
    defaults = {
        "timestamp_monotonic": 0.0,
        "timestamp_utc": datetime(2026, 12, 11, tzinfo=UTC),
        "sensor_id": "depth_primary",
        "value": 2.01,
        "unit": Units.METER,
        "sequence": 0,
    }  # mock datalar
    defaults.update(kwargs)
    return SensorSample(**defaults)


def test_gecerli_ornek_olusur():
    s = make_sample()
    assert s.valid is True
    assert s.unit == Units.METER
    assert s.timestamp_utc_iso.startswith("2026-12-11")


def test_naive_datetime_reddedilir():
    naive = datetime(2026, 12, 11)  # tzinfo yok
    with pytest.raises(ValueError):
        make_sample(timestamp_utc=naive)


def test_utc_olmayan_saat_reddedilir():
    istanbul = timezone(timedelta(hours=3))
    with pytest.raises(ValueError):
        make_sample(timestamp_utc=datetime(2026, 12, 11, tzinfo=istanbul))


def test_birim_bos_reddedilir():
    with pytest.raises(ValueError):
        make_sample(unit="")


def test_nan_deger_reddedilir():
    with pytest.raises(ValueError):
        make_sample(value=float("nan"))


def test_is_stale_calisir():
    s = make_sample(timestamp_monotonic=100.0)
    assert not s.is_stale(now_monotonic=100.4, max_age_s=0.5)
    assert s.is_stale(now_monotonic=101.0, max_age_s=0.5)


def test_ornek_degistirilemez():
    s = make_sample()
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.value = 99.0  # type: ignore[misc] — bilinçli ihlal, reddedilmeli
