"""Fishial v0.10.2 TorchScript adapter, following the supplied inference.py.

Uses its no-polygon crop path, RGB resize/normalization and scoring formulas.
No training-time architecture dependencies or dynamic execution of vendor code.
"""
from pathlib import Path
import json
import math
import cv2
import numpy as np
from .classification import Prediction
from .detection import Detection


class FishialClassifier:
    species_supported = True

    def __init__(self, model: str, confidence: float, fish_labels: list[str],
                 method: str = "natural_centroid", device: str = "cpu"):
        import torch
        self.torch = torch
        self.device, self.confidence, self.method = device, confidence, method
        self.fish_labels = {label.casefold() for label in fish_labels}
        if method not in {"natural_centroid", "arcface_logits"}:
            raise ValueError("Fishial method must be natural_centroid or arcface_logits")
        self.score_type = "cosine_similarity" if method == "natural_centroid" else "softmax_probability"
        path = Path(model)
        try:
            info = json.loads(path.with_name("info.json").read_text())
            self.input_size = tuple(info["image_size"])
            if len(self.input_size) != 2 or any(type(v) is not int or v <= 0 for v in self.input_size):
                raise ValueError("info.json image_size must contain positive height and width")
            self.model = torch.jit.load(str(path), map_location=device).eval()
            self.class_mapping = {int(k): v for k, v in json.loads(
                bytes(self.model.class_mapping_json_bytes.cpu().tolist()).decode("utf-8")).items()}
            self.num_classes = info["num_of_class"]
            if set(self.class_mapping) != set(range(self.num_classes)):
                raise ValueError("Embedded class IDs do not match info.json num_of_class")
            if method == "natural_centroid":
                self.centroids = self.model.natural_centroids.to(device).float()
                self.labels = self.model.natural_labels.to(device).long()
                if (self.centroids.ndim != 2 or self.labels.ndim != 1 or
                        len(self.labels) != len(self.centroids) or not len(self.labels) or
                        self.labels.min().item() < 0 or self.labels.max().item() >= self.num_classes):
                    raise ValueError("Invalid embedded natural centroid labels")
        except Exception as exc:
            raise RuntimeError(f"Cannot load Fishial bundle {str(path)!r}: {exc}") from exc

    def preprocess(self, crop: np.ndarray):
        # OpenCV produces BGR; vendor inference.py expects RGB NumPy input.
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size[1], self.input_size[0]), interpolation=cv2.INTER_LINEAR)
        # Same standard normalization as Albumentations Normalize(max_pixel_value=255).
        mean = np.array([.485, .456, .406], dtype=np.float32) * np.float32(255)
        denominator = np.reciprocal(np.array([.229, .224, .225], dtype=np.float32) * np.float32(255))
        normalized = (resized.astype(np.float32) - mean) * denominator
        return self.torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1))).unsqueeze(0).to(self.device)

    def classify(self, crop: np.ndarray, detection: Detection) -> Prediction:
        if detection.label.casefold() not in self.fish_labels:
            return Prediction(detection.label, None, detection.confidence,
                              species_status="unsupported", score_type="detector_score")
        torch = self.torch
        with torch.inference_mode():
            embedding, logits = self.model(self.preprocess(crop))
            if self.method == "arcface_logits":
                if logits.shape != (1, self.num_classes):
                    raise RuntimeError("Fishial logits do not match class mapping")
                scores = torch.softmax(logits, dim=-1)
            else:
                similarities = torch.nn.functional.normalize(embedding, p=2, dim=1) @ self.centroids.t()
                scores = torch.full((1, self.num_classes), float('-inf'), device=self.device)
                scores.scatter_reduce_(1, self.labels.unsqueeze(0), similarities, reduce="amax", include_self=False)
                scores[scores == float('-inf')] = -1.0
            score, index = scores.max(dim=1)
        score = float(score.item())
        mapping = self.class_mapping.get(int(index.item()), {})
        name = mapping.get("label")
        known = (isinstance(name, str) and bool(name.strip()) and
                 name.casefold() not in {"unknown", "other", "unidentified"} and
                 not name.startswith("Class ") and bool(mapping.get("species_id")))
        if not math.isfinite(score):
            return Prediction("unknown", None, None, species_status="unknown", score_type=self.score_type)
        if score < self.confidence or not known:
            return Prediction("unknown", None, score, species_status="unknown", score_type=self.score_type)
        return Prediction("fish", name, score, species_status="predicted", score_type=self.score_type)
