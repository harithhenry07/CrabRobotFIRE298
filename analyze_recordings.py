"""Analyze recordings and write JSON/CSV beside each clip."""
import argparse
import logging
from pathlib import Path
from aquatic_vision.analysis import analyze_clip, save_report
from aquatic_vision.classification import build_classifier
from aquatic_vision.config import load_config
from aquatic_vision.detection import build_detector


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--input", help="Video file or directory; defaults to recording output directory")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        cfg = load_config(args.config)
        source = Path(args.input or cfg["recording"]["output_dir"])
        clips = [source] if source.is_file() else sorted(
            p for p in source.glob("*") if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"})
        if not clips:
            raise ValueError(f"No recordings found at {source}")
        detector = build_detector(cfg["detection"])
        opts = cfg["classification"]
        classifier = build_classifier(opts, cfg["detection"].get("device", "cpu"))
        failed = False
        for clip in clips:
            try:
                report = analyze_clip(clip, detector, classifier, opts["sample_seconds"], opts["min_observations"])
                report["model_configuration"] = {"detection": cfg["detection"], "classification": opts}
                logging.info("Saved %s", save_report(clip, report))
            except Exception:
                logging.exception("Failed to analyze %s", clip)
                failed = True
        return int(failed)
    except Exception as exc:
        logging.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
