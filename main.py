"""Live/file detection and event-triggered recording."""
import argparse
from datetime import datetime, timezone
import logging
from pathlib import Path
import time
import cv2
from aquatic_vision.camera import OpenCVCamera
from aquatic_vision.config import load_config
from aquatic_vision.detection import build_detector
from aquatic_vision.recording import EventRecorder


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--source", help="USB index or prerecorded video path")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--camera-only", action="store_true", help="Test camera/manual recording without loading models")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    recorder = None
    try:
        cfg = load_config(args.config)
        if args.source is not None:
            cfg["camera"]["source"] = int(args.source) if args.source.isdecimal() else args.source
        preview = cfg["preview"] and not args.headless
        detector = None if args.camera_only else build_detector(cfg["detection"])
        with OpenCVCamera(**cfg["camera"]) as camera:
            recorder = EventRecorder(fps=camera.fps, **cfg["recording"])
            previous_time = time.monotonic()
            while (frame := camera.read()) is not None:
                detections = detector.detect(frame.image) if detector else []
                key = -1
                if preview:
                    display = frame.image.copy()
                    for detection in detections:
                        x1, y1, x2, y2 = detection.box
                        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(display, f"{detection.label} {detection.confidence:.2f}",
                                    (x1, max(15, y1)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
                    now = time.monotonic()
                    fps = 1 / max(now - previous_time, 1e-6)
                    previous_time = now
                    status = (f"{recorder.state.value} {recorder.duration(frame.timestamp):.1f}s "
                              f"Saved:{len(recorder.saved_paths)} FPS:{fps:.1f}")
                    cv2.putText(display, status, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
                    if detector is None or not detector.class_ids:
                        cv2.putText(display, "Auto detection unavailable | r: manual recording", (10, 44),
                                    cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 165, 255), 1)
                    cv2.imshow("Aquatic crab vision | q quit | r record | s screenshot", display)
                    key = cv2.waitKey(1) & 0xff
                if key == ord("q"):
                    break
                recorder.process(frame.image, frame.timestamp, bool(detections), key == ord("r"))
                if key == ord("s"):
                    directory = Path(cfg["recording"]["output_dir"])
                    directory.mkdir(parents=True, exist_ok=True)
                    name = datetime.now(timezone.utc).strftime("screenshot_%Y%m%dT%H%M%S_%fZ.png")
                    if not cv2.imwrite(str(directory / name), frame.image):
                        raise RuntimeError("Failed to save screenshot")
    except KeyboardInterrupt:
        logging.info("Interrupted; closing camera and clip")
    except Exception as exc:
        logging.error("%s", exc)
        return 1
    finally:
        if recorder:
            recorder.close()
            logging.info("Saved %d clips", len(recorder.saved_paths))
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
