import dataclasses
from datetime import UTC, datetime, timedelta, timezone

import pytest

from rov_lab.core.models import BoundingBox, Detection, SensorSample, Units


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


def make_bbox(**kwargs) -> BoundingBox:
    """Geçerli, ekranın ortasındaki normalize kutu."""
    defaults = {"x_center": 0.5, "y_center": 0.5, "width": 0.5, "height": 0.5}
    defaults.update(kwargs)
    return BoundingBox(**defaults)


def make_detection(**kwargs) -> Detection:
    """Geçerli bir tespit üret; testler yalnızca ilgilendiği alanı ezer."""
    defaults = {
        "class_name": "rov",
        "confidence": 0.9,
        "bbox": make_bbox(),
        "timestamp": datetime(2026, 12, 11, tzinfo=UTC),
    }
    defaults.update(kwargs)
    return Detection(**defaults)


def test_piksel_kutusu_normalize_edilir():
    bbox = BoundingBox.from_xyxy(
        x1=160, y1=120, x2=480, y2=360, frame_width=640, frame_height=480
    )
    assert bbox.center == pytest.approx((0.5, 0.5))
    assert bbox.width == pytest.approx(0.5)
    assert bbox.height == pytest.approx(0.5)


def test_normalize_kutu_piksele_geri_cevrilir():
    bbox = make_bbox(x_center=0.5, y_center=0.5, width=0.5, height=0.5)
    assert bbox.to_xyxy_pixels(frame_width=640, frame_height=480) == pytest.approx(
        (160, 120, 480, 360)
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"x_center": -0.01},
        {"x_center": 1.01},
        {"y_center": -0.01},
        {"y_center": 1.01},
        {"width": 0.0},
        {"width": 1.01},
        {"height": 0.0},
        {"height": 1.01},
    ],
)
def test_normalize_kutu_sinirlari_reddedilir(kwargs):
    with pytest.raises(ValueError):
        make_bbox(**kwargs)


def test_normalize_kutu_gecersiz_kare_boyutu_reddedilir():
    with pytest.raises(ValueError):
        BoundingBox.from_xyxy(0, 0, 10, 10, frame_width=0, frame_height=480)


def test_normalize_kutu_ters_koseleri_reddedilir():
    with pytest.raises(ValueError):
        BoundingBox.from_xyxy(480, 360, 160, 120, frame_width=640, frame_height=480)


def test_gecerli_tespit_olusur():
    detection = make_detection()
    assert detection.class_name == "rov"
    assert detection.confidence == pytest.approx(0.9)
    assert detection.bbox.center == (0.5, 0.5)
    assert detection.timestamp.tzinfo is UTC


@pytest.mark.parametrize("confidence", [-0.1, 1.1, float("nan"), float("inf")])
def test_tespit_gecersiz_confidence_reddedilir(confidence):
    with pytest.raises(ValueError):
        make_detection(confidence=confidence)


def test_tespit_bos_sinif_adi_reddedilir():
    with pytest.raises(ValueError):
        make_detection(class_name="   ")


def test_tespit_naive_timestamp_reddedilir():
    with pytest.raises(ValueError):
        make_detection(timestamp=datetime(2026, 12, 11))


def test_tespit_utc_olmayan_timestamp_reddedilir():
    istanbul = timezone(timedelta(hours=3))
    with pytest.raises(ValueError):
        make_detection(timestamp=datetime(2026, 12, 11, tzinfo=istanbul))


def test_tespit_degistirilemez():
    detection = make_detection()
    with pytest.raises(dataclasses.FrozenInstanceError):
        detection.class_name = "baska"  # type: ignore[misc] — bilinçli ihlal
