"""The smallest useful pipeline: detect, track and count across a line.

Run it with no arguments to use the built-in synthetic scene (no weights, no
video file), or point it at a real clip:

    python examples/quickstart.py
    python examples/quickstart.py street.mp4
"""

from __future__ import annotations

import sys

from visionflow import Config, Pipeline


def main(source: str = "demo") -> int:
    config = Config.from_dict(
        {
            "source": {"path": source, "max_frames": 300},
            # The synthetic backend needs no weights; swap in "yolo" for real video.
            "detector": {
                "backend": "synthetic" if source == "demo" else "yolo",
                "weights": "yolov8n.pt",
                "confidence": 0.3,
            },
            "analytics": {
                "lines": [
                    {"name": "midline", "start": [64, 360], "end": [1216, 360]}
                ]
            },
            "output": {"video": "outputs/quickstart.mp4"},
        }
    )

    pipeline = Pipeline.from_config(config)
    summary = pipeline.run(progress=True)

    print(f"\nprocessed {summary.frames} frames at {summary.average_fps:.1f} FPS")
    print(f"saw {summary.unique_objects} distinct objects")
    for name, counts in summary.line_counts.items():
        print(f"{name}: {counts['in']} in, {counts['out']} out")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "demo"))
