"""End-to-end pipeline tests.

These run the real pipeline -- detector, tracker, analytics, renderer, sinks --
against the synthetic scene, so they cover the wiring that unit tests cannot.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from visionflow.config import Config
from visionflow.core.pipeline import Pipeline, RunSummary, build_detector
from visionflow.detection.synthetic import SyntheticDetector
from visionflow.io.sink import JSONLSink
from visionflow.io.source import SyntheticSource
from visionflow.utils.scene import SyntheticScene

cv2 = pytest.importorskip("cv2")

FRAMES = 90


def build(config_dict=None, frames: int = FRAMES, seed: int = 5) -> Pipeline:
    """A pipeline whose detector and source share one synthetic scene."""
    scene = SyntheticScene(width=640, height=480, num_actors=5, num_frames=frames, seed=seed)
    base = {
        "source": {"path": "demo", "max_frames": frames},
        "detector": {"backend": "synthetic", "confidence": 0.1},
    }
    if config_dict:
        for key, value in config_dict.items():
            base.setdefault(key, {})
            if isinstance(value, dict):
                base[key] = {**base.get(key, {}), **value}
            else:
                base[key] = value

    return Pipeline(
        config=Config.from_dict(base),
        detector=SyntheticDetector(scene=scene, confidence_threshold=0.1, seed=seed),
        source=SyntheticSource(scene=scene, max_frames=frames),
    )


# ------------------------------------------------------------------- assembly
def test_pipeline_builds_from_a_config():
    pipeline = build()
    assert pipeline.tracker is not None
    assert pipeline.counter is not None
    assert pipeline.history is not None
    assert pipeline.heatmap is None  # off by default


def test_build_detector_dispatches_on_the_backend():
    config = Config.from_dict({"detector": {"backend": "synthetic"}})
    assert isinstance(build_detector(config), SyntheticDetector)


def test_build_detector_rejects_an_unknown_backend():
    config = Config.from_dict({"detector": {"backend": "synthetic"}})
    config.detector.backend = "nonsense"  # bypass validation deliberately
    with pytest.raises(ValueError, match="unknown detector backend"):
        build_detector(config)


def test_tracker_can_be_disabled():
    pipeline = build({"tracker": {"enabled": False}})
    assert pipeline.tracker is None
    result = pipeline.process(np.zeros((480, 640, 3), np.uint8), 0, 0.0)
    assert not result.detections.is_tracked.any()


def test_class_names_are_resolved_to_indices():
    pipeline = build({"detector": {"classes": ["person", "car"]}})
    assert pipeline.detector.classes == [0, 2]


def test_an_unknown_class_name_is_rejected():
    with pytest.raises(KeyError, match="unknown class"):
        build({"detector": {"classes": ["unicorn"]}})


def test_the_tracker_is_told_the_strided_frame_rate():
    scene = SyntheticScene(num_frames=10)
    pipeline = Pipeline(
        config=Config.from_dict(
            {"source": {"path": "demo"}, "detector": {"backend": "synthetic"}}
        ),
        detector=SyntheticDetector(scene=scene),
        source=SyntheticSource(scene=scene, fps=15.0, max_frames=10),
    )
    assert pipeline.fps == pytest.approx(15.0)
    assert pipeline.tracker.frame_rate == pytest.approx(15.0)


# --------------------------------------------------------------- frame by frame
def test_process_returns_tracked_detections():
    pipeline = build()
    for index, timestamp, frame in pipeline.source:
        result = pipeline.process(frame, index, timestamp)
        if index > 3:
            assert len(result.detections) > 0
            assert result.detections.is_tracked.all()
            break


def test_process_populates_stats():
    pipeline = build()
    index, timestamp, frame = next(iter(pipeline.source))
    result = pipeline.process(frame, index, timestamp)
    assert "fps" in result.stats
    assert "lines" not in result.stats  # none configured


def test_annotate_returns_a_frame_of_the_same_shape():
    pipeline = build()
    index, timestamp, frame = next(iter(pipeline.source))
    result = pipeline.process(frame, index, timestamp)
    annotated = pipeline.annotate(frame, result)
    assert annotated.shape == frame.shape
    assert not np.array_equal(annotated, frame)  # something was drawn


def test_annotate_does_not_mutate_the_source_frame():
    pipeline = build()
    index, timestamp, frame = next(iter(pipeline.source))
    original = frame.copy()
    pipeline.annotate(frame, pipeline.process(frame, index, timestamp))
    assert np.array_equal(frame, original)


# ---------------------------------------------------------------------- runs
def test_full_run_produces_a_summary():
    summary = build().run()
    assert isinstance(summary, RunSummary)
    assert summary.frames == FRAMES
    assert summary.detections > 0
    assert summary.unique_objects > 0
    assert "detect" in summary.stage_timings_ms


def test_run_tracks_the_right_number_of_objects():
    """Five actors in the scene should produce five unique tracks, not more."""
    summary = build().run()
    assert summary.unique_objects == 5


def test_run_writes_every_configured_output(tmp_path):
    video = tmp_path / "out.mp4"
    jsonl = tmp_path / "out.jsonl"
    csv_path = tmp_path / "events.csv"

    pipeline = build(
        {
            "analytics": {
                "lines": [{"name": "gate", "start": [40, 240], "end": [600, 240]}]
            },
            "output": {
                "video": str(video),
                "jsonl": str(jsonl),
                "csv": str(csv_path),
            },
        }
    )
    summary = pipeline.run()

    assert video.exists() and video.stat().st_size > 0
    assert jsonl.exists() and csv_path.exists()
    assert len(summary.outputs) == 3

    records = [json.loads(line) for line in jsonl.read_text().splitlines()]
    assert len(records) == FRAMES
    assert records[-1]["frame"] == FRAMES - 1

    capture = cv2.VideoCapture(str(video))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == FRAMES
    capture.release()


def test_line_counting_runs_end_to_end():
    pipeline = build(
        {
            "analytics": {
                "lines": [{"name": "gate", "start": [40, 240], "end": [600, 240]}]
            }
        }
    )
    summary = pipeline.run()
    counts = summary.line_counts["gate"]
    assert counts["in"] + counts["out"] > 0
    assert counts["net"] == counts["in"] - counts["out"]


def test_zone_monitoring_runs_end_to_end():
    pipeline = build(
        {
            "analytics": {
                "zones": [
                    {
                        "name": "box",
                        "polygon": [[100, 100], [540, 100], [540, 380], [100, 380]],
                        "anchor": "center",
                        "max_occupancy": 2,
                    }
                ]
            }
        }
    )
    summary = pipeline.run()
    stats = summary.zone_counts["box"]
    assert stats["unique"] > 0
    assert stats["peak_occupancy"] > 0


def test_heatmap_accumulates_over_a_run():
    pipeline = build({"analytics": {"heatmap": {"enabled": True, "radius": 20}}})
    pipeline.run()
    assert pipeline.heatmap is not None
    assert pipeline.heatmap.accumulator.sum() > 0
    assert pipeline.heatmap.stats()["frames"] == FRAMES


def test_speed_estimation_runs_end_to_end():
    pipeline = build(
        {"analytics": {"speed": {"enabled": True, "metres_per_pixel": 0.05}}}
    )
    pipeline.run()
    assert pipeline.speed is not None
    assert pipeline.speed.stats()["tracked"] > 0


def test_events_are_collected_on_the_pipeline():
    pipeline = build(
        {
            "analytics": {
                "zones": [
                    {
                        "name": "box",
                        "polygon": [[100, 100], [540, 100], [540, 380], [100, 380]],
                        "anchor": "center",
                    }
                ]
            }
        }
    )
    summary = pipeline.run()
    assert summary.events == len(pipeline.all_events)
    assert any(e.kind == "zone_enter" for e in pipeline.all_events)


def test_on_frame_callback_receives_every_frame():
    seen = []
    build(frames=20).run(on_frame=lambda result, frame: seen.append((result, frame)))
    assert len(seen) == 20
    assert seen[0][1] is not None  # a callback implies annotation is needed


def test_rendering_is_skipped_when_nothing_wants_pixels():
    pipeline = build(frames=20)
    pipeline.run()
    assert "render" not in pipeline.timer.totals


def test_rendering_happens_when_a_video_is_written(tmp_path):
    pipeline = build(frames=20, config_dict={"output": {"video": str(tmp_path / "o.mp4")}})
    pipeline.run()
    assert "render" in pipeline.timer.totals


def test_visualization_can_be_disabled(tmp_path):
    pipeline = build(
        frames=20,
        config_dict={
            "output": {"video": str(tmp_path / "o.mp4")},
            "visualization": {"enabled": False},
        },
    )
    pipeline.run()
    assert "render" not in pipeline.timer.totals


def test_explicit_sinks_override_the_config(tmp_path):
    jsonl = tmp_path / "explicit.jsonl"
    pipeline = build(frames=20)
    pipeline.run(sinks=[JSONLSink(jsonl)])
    assert jsonl.exists()


def test_summary_serialises_to_json():
    summary = build(frames=20).run()
    encoded = json.dumps(summary.to_dict())
    assert "average_fps" in encoded


def test_reset_clears_state_but_keeps_the_models():
    pipeline = build(frames=20)
    pipeline.run()
    detector = pipeline.detector
    pipeline.reset()

    assert pipeline.frames_processed == 0
    assert pipeline.total_detections == 0
    assert pipeline.all_events == []
    assert pipeline.counter.unique_total == 0
    assert pipeline.detector is detector


def test_hud_lines_describe_the_active_analytics():
    pipeline = build(
        frames=20,
        config_dict={
            "analytics": {
                "lines": [{"name": "gate", "start": [40, 240], "end": [600, 240]}]
            }
        },
    )
    pipeline.run()
    labels = [label for label, _ in pipeline.hud_lines()]
    assert "FPS" in labels
    assert "gate" in labels


def test_repr_is_informative():
    text = repr(build(frames=5))
    assert "SyntheticDetector" in text
    assert "ByteTrack" in text
