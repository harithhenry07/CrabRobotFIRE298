from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import csv
import json
from .camera import OpenCVCamera
from .classification import Classifier
from .detection import Detector


def analyze_clip(path: Path, detector: Detector, classifier: Classifier,
                 sample_seconds: float = 1, min_observations: int = 2) -> dict:
    if sample_seconds <= 0 or min_observations < 1:
        raise ValueError("Sampling interval and minimum observations must be positive")
    observations = []
    sampled = 0
    next_sample = 0.0
    with OpenCVCamera(str(path)) as camera:
        while (frame := camera.read()) is not None:
            if frame.timestamp + 1e-8 < next_sample:
                continue
            next_sample = frame.timestamp + sample_seconds
            sampled += 1
            for detection in detector.detect(frame.image):
                h, w = frame.image.shape[:2]
                x1, y1, x2, y2 = detection.box
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                prediction = classifier.classify(frame.image[y1:y2, x1:x2], detection)
                observations.append({"timestamp_seconds": frame.timestamp,
                                     "box": [x1, y1, x2, y2],
                                     "detector_label": detection.label,
                                     "detector_confidence": detection.confidence,
                                     **asdict(prediction)})
    # One score per label per sampled frame: multiple animals in one frame cannot
    # satisfy the multiple-frame evidence requirement.
    groups = defaultdict(dict)
    for obs in observations:
        key = (obs["category"], obs["species"], obs["species_status"], obs["score_type"])
        scores = groups[key]
        t = obs["timestamp_seconds"]
        if obs["confidence"] is not None:
            scores[t] = max(scores.get(t, float("-inf")), obs["confidence"])
    predictions = []
    for (category, species, species_status, score_type), scores in sorted(groups.items(), key=lambda item: str(item[0])):
        supported = len(scores) >= min_observations and category != "unknown"
        predictions.append({"category": category if supported else "unknown",
                            "possible_species": species if supported else None,
                            "confidence": sum(scores.values()) / len(scores) if supported else None,
                            "support_frames": len(scores), "timestamps_seconds": sorted(scores),
                            "species_status": species_status if supported else "unknown",
                            "score_type": score_type})
    if not predictions:
        predictions = [{"category": "unknown", "possible_species": None, "confidence": None,
                        "support_frames": 0, "timestamps_seconds": [],
                        "species_status": "unknown", "score_type": None}]
    return {"video": str(path.resolve()), "species_supported": bool(classifier.species_supported),
            "classifier": type(classifier).__name__, "sampled_frames": sampled,
            "confidence_meaning": "Mean model score across supporting frames; not calibrated accuracy",
            "predictions": predictions, "observations": observations}


def save_report(path: Path, report: dict) -> tuple[Path, Path]:
    json_path = path.with_suffix(path.suffix + ".json")
    csv_path = path.with_suffix(path.suffix + ".csv")
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with csv_path.open("w", newline="") as stream:
        fields = ["video", "category", "possible_species", "confidence", "support_frames", "timestamps_seconds", "species_status", "score_type"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for prediction in report["predictions"]:
            writer.writerow({"video": report["video"], **prediction,
                             "timestamps_seconds": json.dumps(prediction["timestamps_seconds"])})
    return json_path, csv_path
