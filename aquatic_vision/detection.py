from dataclasses import dataclass
from typing import Protocol
from pathlib import Path
import logging
import numpy as np


@dataclass(frozen=True)
class Detection:
    box: tuple[int, int, int, int]
    label: str
    confidence: float


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]: ...


def load_yolo(model: str, task: str):
    try:
        if not model:
            raise ValueError("A model name or path is required")
        if ("/" in model or "\\" in model) and not Path(model).is_file():
            raise FileNotFoundError(f"Model path does not exist: {model}")
        from ultralytics import YOLO
        loaded = YOLO(model)
        if loaded.task != task:
            raise ValueError(f"Expected {task} model, got {loaded.task}")
        return loaded
    except Exception as exc:
        raise RuntimeError(f"Cannot load {task} model {model!r}: {exc}") from exc


class YOLODetector:
    def __init__(self, model: str, confidence: float, animal_classes: list[str],
                 device: str = "cpu"):
        self.model = load_yolo(model, "detect")
        self.confidence, self.device = confidence, device
        names = self.model.names
        self.names = dict(enumerate(names)) if isinstance(names, list) else names
        allowed = {name.casefold() for name in animal_classes}
        self.class_ids = [i for i, name in self.names.items() if name.casefold() in allowed]
        logging.info("Actual detector classes: %s", self.names)
        logging.info("Qualifying classes: %s", [self.names[i] for i in self.class_ids])
        if not self.class_ids:
            logging.warning("No configured aquatic classes exist in this model. Automatic recording is disabled. "
                            "Supply aquatic-trained weights; manual recording remains available.")

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if not self.class_ids:
            return []
        results = self.model.predict(frame, conf=self.confidence, classes=self.class_ids,
                                     device=self.device, verbose=False)
        detections = []
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())
                if class_id in self.class_ids and confidence >= self.confidence:
                    detections.append(Detection(tuple(int(v) for v in box.xyxy[0].tolist()),
                                                self.names[class_id], confidence))
        return detections
