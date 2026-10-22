from dataclasses import dataclass
from typing import Protocol
import numpy as np
from .detection import Detection, load_yolo


@dataclass(frozen=True)
class Prediction:
    category: str
    species: str | None
    confidence: float | None
    species_status: str = "unsupported"
    score_type: str = "model_score"


class Classifier(Protocol):
    species_supported: bool
    def classify(self, crop: np.ndarray, detection: Detection) -> Prediction: ...


class DetectorBaseline:
    """General animal category baseline, using actual detector scores, not species inference."""
    species_supported = False

    def __init__(self, confidence: float = 0.6):
        self.confidence = confidence

    def classify(self, crop: np.ndarray, detection: Detection) -> Prediction:
        return Prediction(detection.label if detection.confidence >= self.confidence else "unknown",
                          None, detection.confidence)


class YOLOClassifier:
    def __init__(self, model: str, confidence: float, label_map: dict, device: str = "cpu"):
        self.model = load_yolo(model, "classify")
        self.confidence, self.label_map, self.device = confidence, label_map, device
        self.species_supported = any(v.get("species") for v in label_map.values())

    def classify(self, crop: np.ndarray, detection: Detection) -> Prediction:
        result = self.model.predict(crop, device=self.device, verbose=False)[0]
        label = result.names[result.probs.top1]
        score = float(result.probs.top1conf.item())
        mapping = self.label_map.get(label)
        if score < self.confidence or not mapping:
            return Prediction("unknown", None, score)
        return Prediction(mapping["category"], mapping.get("species"), score,
                          species_status="predicted" if mapping.get("species") else "unsupported")


def build_classifier(config: dict, device: str = "cpu") -> Classifier:
    backend = config.get("backend", "yolo" if config.get("model") else "baseline")
    if backend == "baseline":
        return DetectorBaseline(config["confidence"])
    if backend == "fishial":
        from .fishial import FishialClassifier
        return FishialClassifier(config["model"], config["confidence"], config["fish_labels"],
                                 config.get("method", "natural_centroid"), device)
    if backend == "yolo":
        return YOLOClassifier(config["model"], config["confidence"], config.get("label_map", {}), device)
    raise ValueError(f"Unknown classification backend: {backend}")
