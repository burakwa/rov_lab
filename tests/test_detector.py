from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pytest

from rov_lab.core.clock import FakeClock
from rov_lab.vision.detector import YoloDetector


@dataclass
class FakeBox:
    """Ultralytics `Boxes` öğesinin testlerde kullandığımız alanları."""

    cls: list[int]
    conf: list[float]
    xyxy: list[list[float]]


class FakeResult:
    """Ultralytics `Results` nesnesinin minimal taklidi."""

    def __init__(self, boxes: list[FakeBox] | None, names: dict[int, str]) -> None:
        self.boxes = boxes
        self.names = names


class FakeModel:
    """Model indirmeyen, deterministik YOLO taklidi."""

    def __init__(self, results: list[FakeResult]) -> None:
        self._results = results
        self.calls: list[dict] = []

    def predict(
        self, source: np.ndarray, conf: float, verbose: bool
    ) -> list[FakeResult]:
        self.calls.append({"source": source, "conf": conf, "verbose": verbose})
        return self._results


def make_box(
    class_id: int = 0,
    confidence: float = 0.9,
    xyxy: tuple[float, float, float, float] = (0, 0, 640, 480),
) -> FakeBox:
    return FakeBox(cls=[class_id], conf=[confidence], xyxy=[list(xyxy)])


def make_frame() -> np.ndarray:
    return np.zeros((480, 640, 3), dtype=np.uint8)


def test_yolo_ciktilari_normalize_tespitlere_cevrilir():
    frame = make_frame()
    clock = FakeClock(start_monotonic=10.0)
    model = FakeModel(
        [
            FakeResult(
                boxes=[
                    make_box(class_id=0, confidence=0.9, xyxy=(0, 0, 640, 480)),
                    make_box(class_id=1, confidence=0.4, xyxy=(320, 240, 640, 480)),
                ],
                names={0: "rov", 1: "kutu"},
            )
        ]
    )
    detector = YoloDetector(clock, confidence_threshold=0.25, model=model)

    detections = detector.detect(frame)

    assert len(detections) == 2
    assert detections[0].class_name == "rov"
    assert detections[0].confidence == pytest.approx(0.9)
    assert detections[0].bbox.center == pytest.approx((0.5, 0.5))
    assert detections[0].bbox.width == pytest.approx(1.0)
    assert detections[0].bbox.height == pytest.approx(1.0)
    assert detections[1].class_name == "kutu"
    assert detections[1].bbox.center == pytest.approx((0.75, 0.75))
    assert detections[1].bbox.width == pytest.approx(0.5)
    assert detections[1].bbox.height == pytest.approx(0.5)
    expected_timestamp = datetime(2026, 12, 11, 8, 30, 10, tzinfo=UTC)
    assert all(d.timestamp == expected_timestamp for d in detections)


def test_model_esik_ve_kare_ile_cagrilir():
    frame = make_frame()
    model = FakeModel([])
    detector = YoloDetector(FakeClock(), confidence_threshold=0.35, model=model)

    detector.detect(frame)

    assert len(model.calls) == 1
    assert model.calls[0]["source"] is frame
    assert model.calls[0]["conf"] == pytest.approx(0.35)
    assert model.calls[0]["verbose"] is False


def test_esik_alti_tespitler_filtrelenir():
    model = FakeModel([FakeResult(boxes=[make_box(confidence=0.1)], names={0: "rov"})])
    detector = YoloDetector(FakeClock(), confidence_threshold=0.25, model=model)

    assert detector.detect(make_frame()) == []


def test_kutu_yoksa_bos_liste_doner():
    model = FakeModel([FakeResult(boxes=None, names={0: "rov"})])
    detector = YoloDetector(FakeClock(), model=model)

    assert detector.detect(make_frame()) == []


def test_hatali_kare_sekli_reddedilir():
    detector = YoloDetector(FakeClock(), model=FakeModel([]))

    with pytest.raises(ValueError):
        detector.detect(np.zeros((480, 640), dtype=np.uint8))


def test_gecersiz_confidence_esigi_reddedilir():
    with pytest.raises(ValueError):
        YoloDetector(FakeClock(), confidence_threshold=1.1, model=FakeModel([]))
