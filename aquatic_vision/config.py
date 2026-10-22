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
    if not isinstance(cfg["detection"]["animal_classes"], list) or not all(
        isinstance(x, str) for x in cfg["detection"]["animal_classes"]
    ):
        raise ValueError("detection.animal_classes must be a list of exact class names")
    if type(cfg["preview"]) is not bool:
        raise ValueError("preview must be true or false")
    source = cfg["camera"]["source"]
    if type(source) is not int and not isinstance(source, str):
        raise ValueError("camera.source must be an integer camera index or video path")
    if isinstance(source, str):
        cfg["camera"]["source"] = str((path.parent / source).resolve())
    cfg["recording"]["output_dir"] = str((path.parent / cfg["recording"]["output_dir"]).resolve())
    # Bare model names remain Ultralytics download aliases; paths resolve beside YAML.
    for section in ("detection", "classification"):
        model = cfg[section]["model"]
        if model and ("/" in model or (path.parent / model).exists()):
            cfg[section]["model"] = str((path.parent / model).resolve())
    return cfg
