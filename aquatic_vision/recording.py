from collections import deque
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np


class State(str, Enum):
    IDLE = "IDLE"
    RECORDING = "RECORDING"
    COOLDOWN = "COOLDOWN"


class VideoSink:
    """Constant-FPS output resampled using source timestamps, preserving elapsed time."""
    def __init__(self, directory: Path, fps: float, shape: tuple):
        directory.mkdir(parents=True, exist_ok=True)
        stem = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid4().hex[:8]
        self.writer = None
        for codec, extension in (("mp4v", ".mp4"), ("MJPG", ".avi")):
            self.path = directory / (stem + extension)
            writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*codec),
                                     fps, (shape[1], shape[0]))
            if writer.isOpened():
                self.writer = writer
                break
            writer.release()
            self.path.unlink(missing_ok=True)
        if self.writer is None:
            raise RuntimeError("Neither MP4/mp4v nor AVI/MJPG video writer could open")
        self.fps, self.shape = fps, shape
        self.origin = None
        self.count = 0
        self.previous = None

    def write(self, frame: np.ndarray, timestamp: float) -> None:
        if frame.shape != self.shape:
            raise RuntimeError("Camera resolution changed during recording")
        if self.origin is None:
            self.origin = timestamp
        target = int(round((timestamp - self.origin) * self.fps))
        while self.count <= target:
            self.writer.write(frame if self.count == target or self.previous is None else self.previous)
            self.count += 1
        self.previous = frame.copy()

    def close(self) -> None:
        self.writer.release()


class EventRecorder:
    def __init__(self, output_dir: str, fps: float, pre_seconds: float = 3,
                 post_seconds: float = 5, consecutive_frames: int = 3,
                 max_buffer_frames: int = 120, sink_factory=VideoSink):
        self.directory, self.fps = Path(output_dir), fps
        self.pre_seconds, self.post_seconds = pre_seconds, post_seconds
        self.consecutive_frames = consecutive_frames
        self.buffer = deque(maxlen=max_buffer_frames)
        self.sink_factory = sink_factory
        self.state = State.IDLE
        self.sink = None
        self.streak = 0
        self.last_detection = 0.0
        self.started = 0.0
        self.manual = False
        self.saved_paths: list[Path] = []

    def process(self, frame: np.ndarray, timestamp: float, detected: bool,
                manual_toggle: bool = False) -> None:
        self.buffer.append((timestamp, frame.copy()))
        while self.buffer and timestamp - self.buffer[0][0] > self.pre_seconds:
            self.buffer.popleft()
        if manual_toggle and self.sink is not None:
            self.sink.write(frame, timestamp)
            self.stop()
            self.buffer.clear()
            return
        self.streak = self.streak + 1 if detected else 0
        if self.sink is None:
            if not manual_toggle and self.streak < self.consecutive_frames:
                return
            self.sink = self.sink_factory(self.directory, self.fps, frame.shape)
            self.manual = manual_toggle
            self.started = self.buffer[0][0]
            self.last_detection = timestamp
            self.state = State.RECORDING
            for buffered_time, buffered_frame in self.buffer:
                self.sink.write(buffered_frame, buffered_time)
            return
        self.sink.write(frame, timestamp)
        if detected or self.manual:
            self.last_detection = timestamp
            self.state = State.RECORDING
        else:
            self.state = State.COOLDOWN
            if timestamp - self.last_detection >= self.post_seconds:
                self.stop()
                self.buffer.clear()

    def duration(self, timestamp: float) -> float:
        return max(0.0, timestamp - self.started) if self.sink is not None else 0.0

    def stop(self) -> None:
        if self.sink is not None:
            self.sink.close()
            self.saved_paths.append(self.sink.path)
            self.sink = None
        self.manual = False
        self.streak = 0
        self.state = State.IDLE

    def close(self) -> None:
        self.stop()
        self.buffer.clear()
