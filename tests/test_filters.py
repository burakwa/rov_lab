from datetime import UTC, datetime, timedelta

import pytest

from rov_lab.core.clock import FakeClock
from rov_lab.core.models import SensorSample, Units
from rov_lab.filters import LowPassFilter, MedianFilter


def ornek(
    value: float,
    t: float = 0.0,
    sensor_id: str = "pressure_primary",
    unit: str = Units.PASCAL,
    valid: bool = True,
    sequence: int = 0,
) -> SensorSample:
    """Geçerli bir test örneği üret; ilgilenilen alan dışındakiler sabit."""
    return SensorSample(
        timestamp_monotonic=t,
        timestamp_utc=datetime(2026, 12, 11, 8, 30, tzinfo=UTC) + timedelta(seconds=t),
        sensor_id=sensor_id,
        value=value,
        unit=unit,
        sequence=sequence,
        valid=valid,
    )


# --- LowPassFilter ---------------------------------------------------------


def test_low_pass_ilk_ornek_aynen_gecer():
    f = LowPassFilter(FakeClock(), alpha=0.5)
    out = f.process(ornek(10.0))
    assert out.value == 10.0
    assert out.valid is True


def test_low_pass_ema_formulu():
    clock = FakeClock()
    f = LowPassFilter(clock, alpha=0.5)
    f.process(ornek(10.0, t=0.0))
    clock.advance(0.1)
    out = f.process(ornek(20.0, t=0.1))
    assert out.value == pytest.approx(15.0)


def test_low_pass_kanallari_bagimsiz():
    clock = FakeClock()
    f = LowPassFilter(clock, alpha=0.5)
    f.process(ornek(10.0, t=0.0, sensor_id="imu_gyro_x", unit=Units.RAD_PER_S))

    y = f.process(ornek(1000.0, t=0.0, sensor_id="imu_gyro_y", unit=Units.RAD_PER_S))
    assert y.value == 1000.0  # y kanalı x'in geçmişinden etkilenmemeli

    clock.advance(0.1)
    x = f.process(ornek(20.0, t=0.1, sensor_id="imu_gyro_x", unit=Units.RAD_PER_S))
    assert x.value == pytest.approx(15.0)


def test_low_pass_gecersiz_alpha_reddedilir():
    for alpha in (0.0, -0.5, 1.5):
        with pytest.raises(ValueError):
            LowPassFilter(FakeClock(), alpha=alpha)


def test_low_pass_bayat_veri_durumu_kirletmez():
    clock = FakeClock()
    f = LowPassFilter(clock, alpha=0.5)
    f.process(ornek(10.0, t=0.0))

    clock.advance(1.5)  # son veri 1 sn'den eski
    bayat = f.process(ornek(1000.0, t=0.0))
    assert bayat.valid is False

    taze = f.process(ornek(20.0, t=clock.now_monotonic()))
    assert taze.valid is True
    assert taze.value == pytest.approx(15.0)  # bayat 1000 duruma karışmadı


def test_low_pass_gecersiz_ornek_filtrelenmez():
    clock = FakeClock()
    f = LowPassFilter(clock, alpha=0.5)
    bozuk = ornek(1000.0, t=0.0, valid=False)

    out = f.process(bozuk)
    assert out.valid is False
    assert out.value == 1000.0

    ilk_taze = f.process(ornek(20.0, t=0.0))
    assert ilk_taze.value == 20.0  # durum bozuk örnekle kirlenmedi


# --- MedianFilter ----------------------------------------------------------


def test_median_spike_yok_eder():
    clock = FakeClock()
    f = MedianFilter(clock, window_size=3)
    degerler = [10.0, 10.0, 1000.0, 10.0, 10.0]

    cikti = []
    for i, deger in enumerate(degerler):
        if i:
            clock.advance(0.1)
        cikti.append(f.process(ornek(deger, t=clock.now_monotonic())).value)

    assert cikti == pytest.approx([10.0, 10.0, 10.0, 10.0, 10.0])


def test_median_kanallari_bagimsiz():
    clock = FakeClock()
    f = MedianFilter(clock, window_size=3)
    f.process(ornek(10.0, t=0.0, sensor_id="pressure_primary"))
    f.process(ornek(10.0, t=0.0, sensor_id="pressure_secondary"))

    clock.advance(0.1)
    f.process(ornek(10.0, t=0.1, sensor_id="pressure_primary"))
    f.process(ornek(10.0, t=0.1, sensor_id="pressure_secondary"))

    clock.advance(0.1)
    spike = f.process(ornek(1000.0, t=0.2, sensor_id="pressure_secondary"))
    assert spike.value == 10.0  # ikincil kanal kendi geçmişiyle süzüldü

    ana = f.process(ornek(10.0, t=0.2, sensor_id="pressure_primary"))
    assert ana.value == 10.0


def test_median_bayat_veri_pencereye_girmez():
    clock = FakeClock()
    f = MedianFilter(clock, window_size=3)
    f.process(ornek(10.0, t=0.0))
    clock.advance(0.1)
    f.process(ornek(10.0, t=0.1))

    clock.advance(1.5)
    bayat = f.process(ornek(20.0, t=0.1))
    assert bayat.valid is False

    # Bayat 20 pencereye girseydi medyan 20 olurdu; değilse 10.
    taze = f.process(ornek(30.0, t=clock.now_monotonic()))
    assert taze.valid is True
    assert taze.value == 10.0


def test_median_gecersiz_pencere_reddedilir():
    for window_size in (0, 1, 2, 4):
        with pytest.raises(ValueError):
            MedianFilter(FakeClock(), window_size=window_size)


# --- Ortak davranış (SampleFilter) ----------------------------------------


def test_filtre_metadata_korunur():
    clock = FakeClock()
    f = MedianFilter(clock, window_size=3)
    ham = ornek(10.0, t=0.0, sequence=7)

    temiz = f.process(ham)
    assert temiz.sensor_id == ham.sensor_id
    assert temiz.unit == ham.unit
    assert temiz.sequence == ham.sequence
    assert temiz.timestamp_monotonic == ham.timestamp_monotonic
    assert temiz.timestamp_utc == ham.timestamp_utc


def test_son_veri_bir_saniyeden_eskiyse_gecersiz():
    clock = FakeClock()
    f = LowPassFilter(clock)
    assert f.latest("pressure_primary") is None

    f.process(ornek(10.0, t=0.0))
    assert f.latest("pressure_primary").valid is True

    clock.advance(1.0)  # tam 1 sn: henüz bayat değil
    assert f.latest("pressure_primary").valid is True

    clock.advance(0.001)  # 1 sn'yi geçti: artık bayat
    assert f.latest("pressure_primary").valid is False


def test_max_age_pozitif_olmali():
    with pytest.raises(ValueError):
        LowPassFilter(FakeClock(), max_age_s=0.0)
