"""Command line interface.

    visionflow run --config configs/traffic.yaml
    visionflow demo --output outputs/demo.mp4
    visionflow zones --source street.mp4 --output configs/street.yaml
    visionflow info

``run`` is the workhorse: a config file describes the whole pipeline, and the
flags on the command line override individual fields for one-off changes
without editing the file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import __version__
from .config import Config, ConfigError
from .utils.logging import get_logger, setup_logging

log = get_logger("cli")


# --------------------------------------------------------------------- helpers
def _parse_classes(value: Optional[str]) -> Optional[List[str]]:
    """``"person,car"`` -> ``["person", "car"]``."""
    if not value:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def _print_summary(summary, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(summary.to_dict(), indent=2))
        return

    print()
    print(f"  frames      {summary.frames}")
    print(f"  elapsed     {summary.elapsed_seconds:.1f}s ({summary.average_fps:.1f} FPS)")
    print(f"  detections  {summary.detections}")
    if summary.unique_objects:
        print(f"  unique      {summary.unique_objects}")

    if summary.class_counts:
        print("\n  by class")
        for name, count in summary.class_counts.items():
            print(f"    {name:<20} {count}")

    if summary.line_counts:
        print("\n  line counts")
        for name, counts in summary.line_counts.items():
            print(
                f"    {name:<20} in {counts['in']:<6} out {counts['out']:<6} "
                f"net {counts['net']}"
            )

    if summary.zone_counts:
        print("\n  zones")
        for name, stats in summary.zone_counts.items():
            print(
                f"    {name:<20} peak {stats['peak_occupancy']:<5} "
                f"unique {stats['unique']:<6} "
                f"avg dwell {stats['average_dwell_seconds']}s"
            )

    if summary.stage_timings_ms:
        stages = "  ".join(f"{k} {v}ms" for k, v in summary.stage_timings_ms.items())
        print(f"\n  timing      {stages}")

    if summary.outputs:
        print("\n  wrote")
        for path in summary.outputs:
            print(f"    {path}")
    print()


def _overrides_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    """Map CLI flags onto dotted config paths, skipping anything not given."""
    mapping = {
        "source.path": args.source,
        "source.stride": args.stride,
        "source.max_frames": args.max_frames,
        "detector.backend": args.backend,
        "detector.weights": args.weights,
        "detector.device": args.device,
        "detector.confidence": args.confidence,
        "detector.image_size": args.image_size,
        "detector.classes": _parse_classes(args.classes),
        "output.video": args.output,
        "output.jsonl": args.jsonl,
        "output.csv": args.csv,
        "log_level": "DEBUG" if args.verbose else None,
    }
    if args.show:
        mapping["output.display"] = True
    if args.no_display:
        mapping["output.display"] = False
    return {k: v for k, v in mapping.items() if v is not None}


# ---------------------------------------------------------------- subcommands
def cmd_run(args: argparse.Namespace) -> int:
    from .core.pipeline import Pipeline

    try:
        config = Config.load(args.config) if args.config else Config()
        config = config.merge_overrides(_overrides_from_args(args))
    except ConfigError as exc:
        log.error("%s", exc)
        return 2

    setup_logging(config.log_level)

    if not any(
        (config.output.video, config.output.jsonl, config.output.csv, config.output.display)
    ):
        log.warning(
            "no outputs configured -- the run will compute analytics and print a "
            "summary, but write nothing. Add --output, --jsonl, --csv or --show."
        )

    try:
        pipeline = Pipeline.from_config(config)
    except (ImportError, FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        return 1

    summary = pipeline.run(progress=not args.quiet)
    _print_summary(summary, as_json=args.json)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Run the whole pipeline on the built-in synthetic scene."""
    from .core.pipeline import Pipeline
    from .detection.synthetic import SyntheticDetector
    from .io.source import SyntheticSource
    from .utils.scene import SyntheticScene

    setup_logging("DEBUG" if args.verbose else "INFO")

    scene = SyntheticScene(
        width=args.width, height=args.height, num_actors=args.actors, num_frames=args.frames
    )
    width, height = scene.width, scene.height

    # Lines and zones are placed relative to the frame so the demo looks right
    # at any resolution.
    config = Config.from_dict(
        {
            "source": {"path": "demo", "max_frames": args.frames},
            "detector": {"backend": "synthetic", "confidence": 0.1},
            "tracker": {"minimum_consecutive_frames": 2},
            "analytics": {
                "lines": [
                    {
                        "name": "midline",
                        "start": [int(width * 0.08), height // 2],
                        "end": [int(width * 0.92), height // 2],
                    }
                ],
                "zones": [
                    {
                        "name": "watch area",
                        "polygon": [
                            [int(width * 0.55), int(height * 0.10)],
                            [int(width * 0.94), int(height * 0.10)],
                            [int(width * 0.94), int(height * 0.45)],
                            [int(width * 0.55), int(height * 0.45)],
                        ],
                        "anchor": "center",
                        "max_occupancy": 3,
                        "dwell_alert_seconds": 2.0,
                    }
                ],
                "heatmap": {"enabled": args.heatmap, "radius": 40, "decay": 0.995},
            },
            "output": {
                "video": args.output,
                "jsonl": args.jsonl,
                "csv": args.csv,
                "display": args.show,
            },
            "visualization": {
                "heatmap": args.heatmap,
                "corner_length": 18,
                "color_by": "track",
            },
        }
    )

    pipeline = Pipeline(
        config=config,
        detector=SyntheticDetector(scene=scene, confidence_threshold=0.1),
        source=SyntheticSource(scene=scene, max_frames=args.frames),
    )
    summary = pipeline.run(progress=not args.quiet)
    _print_summary(summary, as_json=args.json)
    return 0


def cmd_zones(args: argparse.Namespace) -> int:
    """Draw zones and lines on a frame and save them as a config."""
    from .utils.zone_editor import run_editor

    setup_logging("INFO")
    try:
        return run_editor(
            source=args.source,
            output=args.output,
            frame_index=args.frame,
            existing=args.config,
        )
    except (FileNotFoundError, ImportError) as exc:
        log.error("%s", exc)
        return 1


def cmd_info(args: argparse.Namespace) -> int:
    """Report the environment and, optionally, a resolved config."""
    setup_logging("INFO")
    print(f"VisionFlow {__version__}")
    print(f"Python     {sys.version.split()[0]}")

    for label, module, attr in (
        ("NumPy", "numpy", "__version__"),
        ("OpenCV", "cv2", "__version__"),
        ("SciPy", "scipy", "__version__"),
        ("Ultralytics", "ultralytics", "__version__"),
        ("ONNX Runtime", "onnxruntime", "__version__"),
        ("PyYAML", "yaml", "__version__"),
    ):
        try:
            module_obj = __import__(module)
            print(f"{label:<11} {getattr(module_obj, attr, 'unknown')}")
        except ImportError:
            print(f"{label:<11} not installed")

    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"{'Torch':<11} {torch.__version__} ({device})")
    except ImportError:
        pass

    if args.config:
        try:
            config = Config.load(args.config)
        except ConfigError as exc:
            log.error("%s", exc)
            return 2
        print(f"\nconfig {args.config} is valid")
        print(f"  source     {config.source.path}")
        print(f"  detector   {config.detector.backend} / {config.detector.weights}")
        print(f"  tracker    {'ByteTrack' if config.tracker.enabled else 'disabled'}")
        print(f"  lines      {len(config.analytics.lines)}")
        print(f"  zones      {len(config.analytics.zones)}")
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    """Write a starter config file."""
    setup_logging("INFO")
    path = Path(args.path)
    if path.exists() and not args.force:
        log.error("%s already exists -- pass --force to overwrite", path)
        return 1

    config = Config()
    config.source.path = args.source or "demo"
    config.output.video = "outputs/annotated.mp4"
    config.output.csv = "outputs/events.csv"
    config.save(path)
    log.info("wrote %s", path)
    return 0


# ---------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="visionflow",
        description="Real-time object detection, tracking and video analytics.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  visionflow demo --output outputs/demo.mp4\n"
            "  visionflow run -c configs/examples/traffic.yaml --source street.mp4\n"
            "  visionflow run --source 0 --show --classes person\n"
            "  visionflow zones --source street.mp4 --output configs/street.yaml\n"
        ),
    )
    parser.add_argument("--version", action="version", version=f"visionflow {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ---- run
    run = subparsers.add_parser("run", help="run a pipeline from a config file")
    run.add_argument("-c", "--config", help="path to a YAML config file")
    run.add_argument("-s", "--source", help="video file, folder, camera index, or URL")
    run.add_argument("-o", "--output", help="write an annotated video here")
    run.add_argument("--jsonl", help="write per-frame results as JSON Lines")
    run.add_argument("--csv", help="write analytics events as CSV")
    run.add_argument("--backend", choices=["yolo", "onnx", "synthetic"], help="detector backend")
    run.add_argument("-w", "--weights", help="model weights path or name")
    run.add_argument("--device", help="cpu, cuda, cuda:0, mps")
    run.add_argument("--confidence", type=float, help="detection confidence threshold")
    run.add_argument("--image-size", type=int, help="inference resolution")
    run.add_argument("--classes", help="comma-separated class names or ids to keep")
    run.add_argument("--stride", type=int, help="process every Nth frame")
    run.add_argument("--max-frames", type=int, help="stop after this many frames")
    run.add_argument("--show", action="store_true", help="open a preview window")
    run.add_argument("--no-display", action="store_true", help="force the preview off")
    run.add_argument("--json", action="store_true", help="print the summary as JSON")
    run.add_argument("-q", "--quiet", action="store_true", help="no progress logging")
    run.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    run.set_defaults(func=cmd_run)

    # ---- demo
    demo = subparsers.add_parser(
        "demo", help="run end to end on a built-in synthetic scene (no weights needed)"
    )
    demo.add_argument("-o", "--output", default="outputs/demo.mp4", help="annotated video path")
    demo.add_argument("--jsonl", help="write per-frame results as JSON Lines")
    demo.add_argument("--csv", help="write analytics events as CSV")
    demo.add_argument("--frames", type=int, default=300, help="scene length")
    demo.add_argument("--actors", type=int, default=8, help="objects in the scene")
    demo.add_argument("--width", type=int, default=1280)
    demo.add_argument("--height", type=int, default=720)
    demo.add_argument("--heatmap", action="store_true", help="overlay a density heatmap")
    demo.add_argument("--show", action="store_true", help="open a preview window")
    demo.add_argument("--json", action="store_true", help="print the summary as JSON")
    demo.add_argument("-q", "--quiet", action="store_true")
    demo.add_argument("-v", "--verbose", action="store_true")
    demo.set_defaults(func=cmd_demo)

    # ---- zones
    zones = subparsers.add_parser("zones", help="draw zones and lines onto a config file")
    zones.add_argument("-s", "--source", required=True, help="video or image to draw on")
    zones.add_argument("-o", "--output", required=True, help="config file to write")
    zones.add_argument("--frame", type=int, default=0, help="which frame to draw on")
    zones.add_argument("-c", "--config", help="start from an existing config")
    zones.set_defaults(func=cmd_zones)

    # ---- info
    info = subparsers.add_parser("info", help="show versions and validate a config")
    info.add_argument("-c", "--config", help="config file to validate")
    info.set_defaults(func=cmd_info)

    # ---- init
    init = subparsers.add_parser("init", help="write a starter config file")
    init.add_argument("path", help="where to write the config")
    init.add_argument("-s", "--source", help="video source to put in it")
    init.add_argument("--force", action="store_true", help="overwrite an existing file")
    init.set_defaults(func=cmd_init)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
