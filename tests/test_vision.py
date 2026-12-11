from pathlib import Path

import cv2
import numpy as np
import pytest

from rov_lab.core.config import CameraSourceConfig
from rov_lab.vision import (
    CameraOpenError,
    FrameProcessor,
    FrameTimer,
    OpenCVFrameSource,
    UnderwaterPreprocessor,
    VisionPipeline,
    create_frame_source,
)


def _write_video(path: Path, frames: list[np.ndarray], fps: float = 10.0) -> None:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height)
    )
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()


# --- Kamera/video kaynağı ---------------------------------------------------


def test_video_dosyasindan_kare_kare_okur(tmp_path):
    path = tmp_path / "test.avi"
    _write_video(
        path,
        [np.full((48, 64, 3), deger, np.uint8) for deger in (30, 90, 150)],
    )

    with OpenCVFrameSource(path) as source:
        frames = list(source.frames())

    assert len(frames) == 3
    assert all(frame.shape == (48, 64, 3) for frame in frames)


def test_olmayan_kaynak_hata_verir(tmp_path):
    with pytest.raises(CameraOpenError):
        OpenCVFrameSource(tmp_path / "yok.mp4")


def test_factory_goreli_video_yolunu_cozer(tmp_path):
    _write_video(tmp_path / "klip.avi", [np.zeros((32, 32, 3), np.uint8)])

    source = create_frame_source(
        CameraSourceConfig(type="video", path="klip.avi"), base_dir=tmp_path
    )
    with source:
        assert source.read() is not None


# --- Su altı ön işleme -------------------------------------------------------


def test_red_kanali_guclendirilir_ve_giris_bozulmaz():
    processor = UnderwaterPreprocessor(red_gain=1.5)
    frame = np.full((16, 16, 3), 100, np.uint8)

    out = processor.correct_color(frame)

    assert out[..., 0].mean() == pytest.approx(100, abs=1)  # B değişmez
    assert out[..., 1].mean() == pytest.approx(100, abs=1)  # G değişmez
    assert out[..., 2].mean() == pytest.approx(150, abs=1)  # R güçlendi
    assert frame[..., 2].mean() == 100  # giriş karesi korunur


def test_clahe_kontrasti_artirir():
    rng = np.random.default_rng(42)
    gri = rng.integers(70, 90, size=(96, 96), dtype=np.uint8)
    frame = cv2.cvtColor(gri, cv2.COLOR_GRAY2BGR)
    processor = UnderwaterPreprocessor(clip_limit=2.0, tile_grid_size=8)

    out = processor.enhance_contrast(frame)

    l_in = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)[..., 0].std()
    l_out = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)[..., 0].std()
    assert l_out > l_in


@pytest.mark.parametrize("shape", [(10, 10), (10, 10, 4)])
def test_gecersiz_kare_reddedilir(shape):
    with pytest.raises(ValueError):
        UnderwaterPreprocessor().process(np.zeros(shape, np.uint8))


@pytest.mark.parametrize(
    "kwargs",
    [{"red_gain": 0}, {"clip_limit": 0}, {"tile_grid_size": 0}],
)
def test_gecersiz_isleme_parametresi_reddedilir(kwargs):
    with pytest.raises(ValueError):
        UnderwaterPreprocessor(**kwargs)


# --- Ölçüm ve hat ------------------------------------------------------------


def test_frame_timer_islem_suresi_ve_fpsi_olcer():
    ticks = iter([10.0, 10.05, 20.0, 20.01])
    timer = FrameTimer(now=lambda: next(ticks))

    first = timer.stop(timer.start())
    second = timer.stop(timer.start())

    assert first.processing_ms == pytest.approx(50.0)
    assert first.instant_fps == pytest.approx(20.0)
    assert second.processing_ms == pytest.approx(10.0)
    assert second.instant_fps == pytest.approx(100.0)
    assert second.average_fps == pytest.approx(2 / 0.06)


class _SabitKazanc(FrameProcessor):
    def process(self, frame: np.ndarray) -> np.ndarray:
        return frame + 10


def test_pipeline_olceklendirir_isler_ve_olcer():
    ticks = iter([0.0, 0.02])
    pipeline = VisionPipeline(
        _SabitKazanc(),
        timer=FrameTimer(now=lambda: next(ticks)),
        resize=(8, 6),
    )

    result = pipeline.process(np.zeros((12, 16, 3), np.uint8))

    assert result.frame.shape == (6, 8, 3)
    assert result.frame[0, 0, 0] == 10
    assert result.metrics.processing_ms == pytest.approx(20.0)
    assert result.metrics.instant_fps == pytest.approx(50.0)


def test_pipeline_gecersiz_resize_reddedilir():
    with pytest.raises(ValueError):
        VisionPipeline(UnderwaterPreprocessor(), resize=(0, 10))
