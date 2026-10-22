from pathlib import Path
import math
import yaml


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    with path.open() as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise ValueError("Configuration must be a YAML mapping")
    for section in ("camera", "detection", "recording", "classification"):
        if not isinstance(cfg.get(section), dict):
            raise ValueError(f"Missing configuration section: {section}")
    for section, keys in {
        "camera": ("width", "height", "fps"),
        "recording": ("consecutive_frames", "max_buffer_frames"),
        "classification": ("sample_seconds", "min_observations"),
    }.items():
        for key in keys:
            value = cfg[section][key]
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{section}.{key} must be positive and finite")
    for key in ("pre_seconds", "post_seconds"):
        value = cfg["recording"][key]
        if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"recording.{key} must be nonnegative and finite")
    for section in ("detection", "classification"):
        if not 0 <= cfg[section]["confidence"] <= 1:
            raise ValueError(f"{section}.confidence must be between 0 and 1")
    for section, key in (("camera", "width"), ("camera", "height"),
                         ("recording", "consecutive_frames"), ("recording", "max_buffer_frames"),
                         ("classification", "min_observations")):
        if type(cfg[section][key]) is not int:
            raise ValueError(f"{section}.{key} must be an integer")
    detection = cfg["detection"]
    entries = detection.get("models", [detection])
    if not isinstance(entries, list) or not entries:
        raise ValueError("detection.models must be a nonempty list")
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("model"), str) or not entry["model"]:
            raise ValueError("Every detector requires a model path")
        if not isinstance(entry.get("animal_classes"), list) or not all(
            isinstance(x, str) for x in entry["animal_classes"]
        ):
            raise ValueError("animal_classes must be a list of exact class names")
    if not 0 <= detection.get("merge_iou", 0.5) <= 1:
        raise ValueError("detection.merge_iou must be between 0 and 1")
    classification = cfg["classification"]
    if classification.get("backend") == "fishial":
        if not isinstance(classification.get("model"), str) or not classification["model"]:
            raise ValueError("Fishial requires a model path")
        if not isinstance(classification.get("fish_labels"), list) or not all(
            isinstance(x, str) for x in classification["fish_labels"]
        ):
            raise ValueError("Fishial fish_labels must be a list of detector labels")
        if classification.get("method", "natural_centroid") not in {"natural_centroid", "arcface_logits"}:
            raise ValueError("Unsupported Fishial scoring method")
    if type(cfg["preview"]) is not bool:
        raise ValueError("preview must be true or false")
    source = cfg["camera"]["source"]
    if type(source) is not int and not isinstance(source, str):
        raise ValueError("camera.source must be an integer camera index or video path")
    if isinstance(source, str):
        cfg["camera"]["source"] = str((path.parent / source).resolve())
    cfg["recording"]["output_dir"] = str((path.parent / cfg["recording"]["output_dir"]).resolve())
    # Bare model names remain Ultralytics download aliases; paths resolve beside YAML.
    for entry in [*entries, classification]:
        model = entry.get("model")
        if model and ("/" in model or (path.parent / model).exists()):
            entry["model"] = str((path.parent / model).resolve())
    return cfg
