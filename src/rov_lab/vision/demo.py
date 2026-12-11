"""Adım 5 demosu: kamera/video -> su altı ön işleme -> canlı gösterim."""

import cv2

from rov_lab.core.config import load_camera_config
from rov_lab.core.console import configure_console
from rov_lab.vision.camera import CameraOpenError, create_frame_source
from rov_lab.vision.pipeline import VisionPipeline
from rov_lab.vision.preprocess import UnderwaterPreprocessor


def main() -> None:
    configure_console()
    cfg = load_camera_config()
    preprocessor = UnderwaterPreprocessor(
        red_gain=cfg.preprocess.red_gain,
        clip_limit=cfg.preprocess.clahe_clip_limit,
        tile_grid_size=cfg.preprocess.clahe_tile_size,
    )
    pipeline = VisionPipeline(
        preprocessor,
        resize=(cfg.pipeline.resize_width, cfg.pipeline.resize_height),
    )

    try:
        source = create_frame_source(cfg.source)
    except CameraOpenError as exc:
        print(f"Kaynak açılamadı: {exc}")
        print("configs/camera.yaml içindeki source.path değerini kontrol et.")
        raise SystemExit(1) from exc

    print("Kamera hattı çalışıyor. Çıkmak için görüntü penceresinde 'q'.")
    with source:
        for frame in source.frames():
            result = pipeline.process(frame)
            display = result.frame.copy()
            if cfg.pipeline.measure_fps:
                label = (
                    f"{result.metrics.processing_ms:.1f} ms | "
                    f"{result.metrics.average_fps:.1f} FPS"
                )
                cv2.putText(
                    display,
                    label,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
            cv2.imshow("ROV Lab - Underwater Vision", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()
    print("Adım 5 tamam — kamera girişi ve su altı ön işleme çalışıyor.")


if __name__ == "__main__":
    main()
