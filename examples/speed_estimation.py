"""Measuring real-world speed from a fixed camera.

The only hard part is calibration. You need four points that lie on the ground
plane and form a shape whose real dimensions you know. On a road, the corners of
a marked patch work well: lane widths are standardised, and dashed lane markings
have a fixed pitch in most jurisdictions.

Get those four points wrong and every reading is wrong by the same factor, with
no symptom other than implausible numbers -- so sanity-check against something
you can verify before trusting the output.
"""

from __future__ import annotations

import numpy as np

from visionflow import Config, Pipeline
from visionflow.analytics.speed import ViewTransformer

# Four points on the road surface, clockwise from the far-left corner.
# Use `visionflow zones --source clip.mp4` to click these off a real frame.
SOURCE_POINTS = [[720, 430], [1180, 430], [1520, 760], [420, 760]]

# What that quadrilateral really measures: 3 lanes across, 40 m along.
ROAD_WIDTH_M = 12.0
ROAD_LENGTH_M = 40.0


def show_calibration() -> None:
    """Print where the calibration corners land in the bird's-eye view."""
    transformer = ViewTransformer.from_rectangle(
        SOURCE_POINTS, ROAD_WIDTH_M, ROAD_LENGTH_M
    )
    projected = transformer.transform(np.asarray(SOURCE_POINTS, dtype=np.float64))
    print("calibration check -- image point -> ground point (metres)")
    for image_point, ground_point in zip(SOURCE_POINTS, projected):
        print(f"  {image_point} -> ({ground_point[0]:5.1f}, {ground_point[1]:5.1f})")

    # A point halfway up the patch should land near half the real length.
    midpoint = np.mean(np.asarray(SOURCE_POINTS, dtype=np.float64), axis=0)
    ground = transformer.transform(midpoint.reshape(1, 2))[0]
    print(f"  patch centre -> ({ground[0]:.1f}, {ground[1]:.1f}) m")


def main() -> int:
    show_calibration()

    config = Config.from_dict(
        {
            "source": {"path": "street.mp4"},
            "detector": {
                "backend": "yolo",
                "weights": "yolov8m.pt",
                "confidence": 0.35,
                "classes": ["car", "bus", "truck", "motorcycle"],
            },
            "tracker": {"lost_track_buffer": 45, "per_class": True},
            "analytics": {
                "speed": {
                    "enabled": True,
                    "source_points": SOURCE_POINTS,
                    "target_size": [ROAD_WIDTH_M, ROAD_LENGTH_M],
                    "speed_limit_kmh": 60,
                    "window": 12,
                }
            },
            "output": {
                "video": "outputs/speed.mp4",
                "csv": "outputs/speeding.csv",
            },
        }
    )

    pipeline = Pipeline.from_config(config)
    summary = pipeline.run(progress=True)

    speeding = [e for e in pipeline.all_events if e.kind == "speed_violation"]
    print(f"\n{len(speeding)} vehicles over the limit out of {summary.unique_objects}")
    for event in speeding[:10]:
        print(
            f"  t={event.timestamp:6.1f}s  track #{event.tracker_id:<4} "
            f"{event.payload['speed_kmh']} km/h"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
