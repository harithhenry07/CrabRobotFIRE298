from dataclasses import dataclass
from typing import Protocol, Iterator
import math
import time
import cv2
import numpy as np


class CameraError(RuntimeError):
    pass


@dataclass
class Frame:
    image: np.ndarray
    timestamp: float


class Camera(Protocol):
    fps: float
    def read(self) -> Frame | None: ...
    def close(self) -> None: ...


class OpenCVCamera:
    """USB uses monotonic time; files use their frame timeline (not processing time)."""
    def __init__(self, source: int | str, width: int = 640, height: int = 480,
                 fps: float = 20):
        self.is_file = isinstance(source, str)
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            self.cap.release()
            raise CameraError(f"Cannot open camera/video {source!r}. Check connection, index and permissions.")
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
        measured = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = measured if math.isfinite(measured) and measured > 0 else fps
        self.index = 0

    def read(self) -> Frame | None:
        ok, image = self.cap.read()
        if not ok or image is None:
            if self.is_file:
                return None
            raise CameraError("Camera disconnected or failed to deliver a frame")
        timestamp = self.index / self.fps if self.is_file else time.monotonic()
        self.index += 1
        return Frame(image, timestamp)

    def close(self) -> None:
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
