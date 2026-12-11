"""Adım 6 demosu: video -> su altı ön işleme -> YOLO tespiti -> gösterim."""

import cv2
import numpy as np

from rov_lab.core.clock import SystemClock
from rov_lab.core.config import load_camera_config
from rov_lab.core.console import configure_console
from rov_lab.core.models import Detection
from rov_lab.vision.camera import CameraOpenError, create_frame_source
from rov_lab.vision.detector import YoloDetector
from rov_lab.vision.pipeline import VisionPipeline
from rov_lab.vision.preprocess import UnderwaterPreprocessor


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> None:
    """Normalize tespitleri kareye çiz; normalize merkezi kırmızı noktayla işaretle."""
    height, width = frame.shape[:2]
    for detection in detections:
        x1, y1, x2, y2 = (
            int(value) for value in detection.bbox.to_xyxy_pixels(width, height)
        )
        center_x = int(detection.bbox.x_center * width)
        center_y = int(detection.bbox.y_center * height)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(frame, (center_x, center_y), 4, (0, 0, 255), -1)
        label = (
            f"{detection.class_name} {detection.confidence:.2f} "
            f"[{detection.bbox.x_center:.2f}, {detection.bbox.y_center:.2f}]"
        )
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 8, 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )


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
        detector = YoloDetector(
            SystemClock(),
            model_path=cfg.detection.model,
            confidence_threshold=cfg.detection.confidence_threshold,
        )
    except OSError as exc:
        print(f"YOLO modeli yüklenemedi: {exc}")
        print("configs/camera.yaml içindeki detection.model değerini kontrol et.")
        raise SystemExit(1) from exc

    try:
        source = create_frame_source(cfg.source)
    except CameraOpenError as exc:
        print(f"Kaynak açılamadı: {exc}")
        print("configs/camera.yaml içindeki source.path değerini kontrol et.")
        raise SystemExit(1) from exc

    print("YOLO tespiti çalışıyor. Çıkmak için görüntü penceresinde 'q'.")
    with source:
        for frame in source.frames():
            result = pipeline.process(frame)
            detections = detector.detect(result.frame)
            display = result.frame.copy()
            draw_detections(display, detections)

            label = f"{len(detections)} tespit"
            if cfg.pipeline.measure_fps:
                label += (
                    f" | {result.metrics.processing_ms:.1f} ms"
                    f" | {result.metrics.average_fps:.1f} FPS"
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
            cv2.imshow("ROV Lab - YOLO Detection", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()
    print("Adım 6 tamam — YOLO hedef tespiti ve normalize kutular çalışıyor.")


if __name__ == "__main__":
    main()
