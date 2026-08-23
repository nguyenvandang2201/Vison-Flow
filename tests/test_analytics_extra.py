"""Tests for speed estimation, heatmaps, trajectories and the object counter."""

from __future__ import annotations

import numpy as np
import pytest
from helpers import box_at

from visionflow.analytics.counter import ObjectCounter
from visionflow.analytics.heatmap import HeatMap
from visionflow.analytics.speed import SpeedEstimator, ViewTransformer
from visionflow.analytics.trajectory import TrackHistory
from visionflow.core.types import Anchor, Detections


def tracked(cx, cy, tracker_id=1, class_id=0, w=40.0, h=80.0):
    return Detections(
        xyxy=box_at(cx, cy, w, h),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([class_id], dtype=np.int32),
        tracker_id=np.array([tracker_id], dtype=np.int32),
    )


# ------------------------------------------------------------- ViewTransformer
def test_identity_transform_returns_the_same_points():
    square = [[0, 0], [10, 0], [10, 10], [0, 10]]
    transformer = ViewTransformer(square, square)
    points = np.array([[3.0, 4.0], [7.5, 2.5]])
    assert transformer.transform(points) == pytest.approx(points, abs=1e-6)


def test_transform_scales_a_rectangle_into_metres():
    # A 200x400 pixel patch that is really 10m wide and 20m deep.
    source = [[0, 0], [200, 0], [200, 400], [0, 400]]
    transformer = ViewTransformer.from_rectangle(source, width_m=10.0, height_m=20.0)
    assert transformer.transform(np.array([[200.0, 400.0]]))[0] == pytest.approx(
        [10.0, 20.0], abs=1e-6
    )
    assert transformer.transform(np.array([[100.0, 200.0]]))[0] == pytest.approx(
        [5.0, 10.0], abs=1e-6
    )


def test_perspective_transform_maps_the_corners_exactly():
    """A trapezoid on the ground becomes a rectangle in the bird's-eye view."""
    source = [[300, 400], [500, 400], [700, 700], [100, 700]]
    target = [[0, 0], [10, 0], [10, 30], [0, 30]]
    transformer = ViewTransformer(source, target)
    projected = transformer.transform(np.asarray(source, dtype=np.float64))
    assert np.allclose(projected, np.asarray(target, dtype=np.float64), atol=1e-6)


def test_transform_of_no_points():
    square = [[0, 0], [10, 0], [10, 10], [0, 10]]
    assert ViewTransformer(square, square).transform(np.empty((0, 2))).shape == (0, 2)


def test_transformer_needs_four_points():
    with pytest.raises(ValueError, match="at least 4 points"):
        ViewTransformer([[0, 0], [1, 1]], [[0, 0], [1, 1]])


# -------------------------------------------------------------- SpeedEstimator
def test_speed_of_a_known_constant_velocity():
    """10 px/frame at 0.1 m/px and 30 FPS is 30 m/s, i.e. 108 km/h."""
    estimator = SpeedEstimator(fps=30.0, metres_per_pixel=0.1, window=10, min_samples=3)
    for frame in range(20):
        estimator.update(tracked(100 + 10 * frame, 300), frame, frame / 30.0)
    assert estimator.speed_of(1) == pytest.approx(108.0, rel=0.02)


def test_a_stationary_object_reads_zero():
    estimator = SpeedEstimator(fps=30.0, metres_per_pixel=0.1)
    for frame in range(15):
        estimator.update(tracked(200, 300), frame, frame / 30.0)
    assert estimator.speed_of(1) == pytest.approx(0.0, abs=1e-6)


def test_no_speed_before_enough_samples():
    estimator = SpeedEstimator(fps=30.0, metres_per_pixel=0.1, min_samples=5)
    for frame in range(3):
        estimator.update(tracked(100 + 10 * frame, 300), frame, frame / 30.0)
    assert estimator.speed_of(1) is None


def test_speed_uses_the_homography_when_given_one():
    source = [[0, 0], [200, 0], [200, 400], [0, 400]]
    transformer = ViewTransformer.from_rectangle(source, width_m=20.0, height_m=40.0)
    estimator = SpeedEstimator(fps=30.0, transformer=transformer, min_samples=3)
    # 0.1 m per pixel in both axes; 10 px/frame at 30 FPS -> 30 m/s -> 108 km/h.
    for frame in range(20):
        estimator.update(tracked(10 + 10 * frame, 200, w=4, h=4), frame, frame / 30.0)
    assert estimator.speed_of(1) == pytest.approx(108.0, rel=0.05)


def test_speed_violation_is_reported_once():
    estimator = SpeedEstimator(
        fps=30.0, metres_per_pixel=0.1, speed_limit_kmh=50.0, min_samples=3
    )
    kinds = []
    for frame in range(30):
        kinds += [
            e.kind
            for e in estimator.update(tracked(100 + 10 * frame, 300), frame, frame / 30.0)
        ]
    assert kinds.count("speed_violation") == 1
    assert estimator.violations == 1


def test_implausible_speeds_are_discarded():
    estimator = SpeedEstimator(
        fps=30.0, metres_per_pixel=1.0, min_samples=2, max_plausible_kmh=100.0
    )
    for frame in range(5):
        estimator.update(tracked(100 + 500 * frame, 300), frame, frame / 30.0)
    assert estimator.speed_of(1) is None


def test_untracked_detections_are_ignored_by_speed():
    estimator = SpeedEstimator(fps=30.0, metres_per_pixel=0.1)
    for frame in range(10):
        estimator.update(Detections(xyxy=box_at(100 + 10 * frame, 300)), frame, frame / 30.0)
    assert estimator.stats()["tracked"] == 0


def test_speed_requires_a_scale():
    with pytest.raises(ValueError, match="metres_per_pixel"):
        SpeedEstimator(fps=30.0)


def test_stale_tracks_are_evicted():
    estimator = SpeedEstimator(fps=30.0, metres_per_pixel=0.1, min_samples=2)
    for frame in range(5):
        estimator.update(tracked(100 + 10 * frame, 300), frame, frame / 30.0)
    assert estimator.speed_of(1) is not None

    for frame in range(5, 100):
        estimator.update(Detections.empty(), frame, frame / 30.0)
    assert estimator.speed_of(1) is None


# --------------------------------------------------------------------- HeatMap
def test_splat_accumulates_at_the_anchor():
    heatmap = HeatMap(width=200, height=200, radius=10, anchor=Anchor.CENTER)
    heatmap.update(tracked(100, 100), 0, 0.0)
    assert heatmap.accumulator[100, 100] == pytest.approx(1.0)
    assert heatmap.accumulator[10, 10] == 0.0


def test_repeated_visits_build_intensity():
    heatmap = HeatMap(width=200, height=200, radius=10, anchor=Anchor.CENTER)
    for frame in range(5):
        heatmap.update(tracked(100, 100), frame, frame / 30.0)
    assert heatmap.accumulator[100, 100] == pytest.approx(5.0)


def test_decay_forgets_old_activity():
    heatmap = HeatMap(width=100, height=100, radius=5, anchor=Anchor.CENTER, decay=0.5)
    heatmap.update(tracked(50, 50), 0, 0.0)
    peak = heatmap.accumulator[50, 50]
    for frame in range(1, 5):
        heatmap.update(Detections.empty(), frame, frame / 30.0)
    assert heatmap.accumulator[50, 50] == pytest.approx(peak * 0.5**4)


def test_splat_near_the_border_is_cropped_not_wrapped():
    heatmap = HeatMap(width=100, height=100, radius=20, anchor=Anchor.CENTER)
    heatmap.update(tracked(2, 2, w=2, h=2), 0, 0.0)
    assert heatmap.accumulator[2, 2] > 0
    assert heatmap.accumulator[90, 90] == 0.0  # nothing wrapped to the far corner


def test_splat_entirely_outside_the_frame_is_a_no_op():
    heatmap = HeatMap(width=100, height=100, radius=5, anchor=Anchor.CENTER)
    heatmap.update(tracked(500, 500, w=2, h=2), 0, 0.0)
    assert heatmap.accumulator.sum() == 0.0


def test_normalized_map_peaks_at_one():
    heatmap = HeatMap(width=100, height=100, radius=8, anchor=Anchor.CENTER)
    for frame in range(3):
        heatmap.update(tracked(50, 50), frame, frame / 30.0)
    assert heatmap.normalized().max() == pytest.approx(1.0)


def test_normalized_empty_map_is_all_zero():
    heatmap = HeatMap(width=50, height=50)
    assert heatmap.normalized().max() == 0.0


def test_hotspots_find_the_busiest_cell():
    heatmap = HeatMap(width=256, height=256, radius=16, anchor=Anchor.CENTER)
    for frame in range(10):
        heatmap.update(tracked(200, 200), frame, frame / 30.0)
    hotspots = heatmap.hotspots(top_k=1, cell=64)
    assert len(hotspots) == 1
    x, y, intensity = hotspots[0]
    assert abs(x - 200) < 64 and abs(y - 200) < 64
    assert intensity == pytest.approx(1.0)


def test_hotspots_of_an_empty_map():
    assert HeatMap(width=64, height=64).hotspots() == []


def test_invalid_decay_is_rejected():
    with pytest.raises(ValueError, match="decay"):
        HeatMap(width=10, height=10, decay=1.5)


# ---------------------------------------------------------------- TrackHistory
def test_history_records_the_path():
    history = TrackHistory(max_length=10, anchor=Anchor.CENTER)
    for frame in range(5):
        history.update(tracked(100 + 10 * frame, 200), frame, frame / 30.0)
    path = history.path(1)
    assert len(path) == 5
    assert path[0] == pytest.approx([100, 200])
    assert path[-1] == pytest.approx([140, 200])


def test_history_is_capped_at_max_length():
    history = TrackHistory(max_length=4, anchor=Anchor.CENTER)
    for frame in range(20):
        history.update(tracked(100 + frame, 200), frame, frame / 30.0)
    assert len(history.path(1)) == 4


def test_distance_travelled_sums_the_path():
    history = TrackHistory(anchor=Anchor.CENTER)
    for frame in range(6):
        history.update(tracked(100 + 10 * frame, 200), frame, frame / 30.0)
    assert history.distance_travelled(1) == pytest.approx(50.0)


def test_displacement_is_the_straight_line():
    history = TrackHistory(anchor=Anchor.CENTER)
    history.update(tracked(100, 200), 0, 0.0)
    history.update(tracked(140, 230), 1, 0.033)
    assert history.displacement(1) == pytest.approx([40.0, 30.0])


@pytest.mark.parametrize(
    "end,expected",
    [((300, 200), "E"), ((100, 20), "N"), ((20, 200), "W"), ((100, 400), "S")],
)
def test_direction_uses_screen_compass_bearings(end, expected):
    history = TrackHistory(anchor=Anchor.CENTER)
    history.update(tracked(100, 200), 0, 0.0)
    history.update(tracked(*end), 1, 0.033)
    assert history.direction(1) == expected


def test_direction_is_none_for_a_stationary_object():
    history = TrackHistory(anchor=Anchor.CENTER)
    history.update(tracked(100, 200), 0, 0.0)
    history.update(tracked(101, 200), 1, 0.033)
    assert history.direction(1) is None


def test_unknown_track_has_an_empty_path():
    assert TrackHistory().path(99).shape == (0, 2)


def test_stale_paths_are_dropped():
    history = TrackHistory(max_age=5, anchor=Anchor.CENTER)
    history.update(tracked(100, 200), 0, 0.0)
    for frame in range(1, 20):
        history.update(Detections.empty(), frame, frame / 30.0)
    assert history.path(1).shape == (0, 2)


# --------------------------------------------------------------- ObjectCounter
def test_counter_counts_current_and_unique():
    counter = ObjectCounter(label_fn={0: "person", 2: "car"}.get)
    counter.update(tracked(100, 100, tracker_id=1, class_id=0), 0, 0.0)
    counter.update(
        Detections(
            xyxy=np.vstack([box_at(100, 100), box_at(300, 300)]),
            class_id=np.array([0, 2], dtype=np.int32),
            tracker_id=np.array([1, 2], dtype=np.int32),
        ),
        1,
        0.033,
    )
    assert counter.current_total == 2
    assert counter.unique_total == 2
    assert counter.unique_summary() == {"person": 1, "car": 1}


def test_counter_does_not_double_count_a_persistent_track():
    counter = ObjectCounter()
    for frame in range(20):
        counter.update(tracked(100, 100, tracker_id=1), frame, frame / 30.0)
    assert counter.unique_total == 1


def test_counter_min_frames_filters_flickers():
    counter = ObjectCounter(min_frames=3)
    counter.update(tracked(100, 100, tracker_id=1), 0, 0.0)
    assert counter.unique_total == 0
    counter.update(tracked(100, 100, tracker_id=1), 1, 0.033)
    counter.update(tracked(100, 100, tracker_id=1), 2, 0.067)
    assert counter.unique_total == 1


def test_counter_ignores_untracked_detections():
    counter = ObjectCounter()
    counter.update(Detections(xyxy=box_at(100, 100)), 0, 0.0)
    assert counter.current_total == 1
    assert counter.unique_total == 0


def test_counter_emits_first_seen_events_when_asked():
    counter = ObjectCounter(emit_events=True, label_fn={0: "person"}.get)
    events = counter.update(tracked(100, 100, tracker_id=1), 0, 0.0)
    assert [e.kind for e in events] == ["object_first_seen"]
    assert events[0].label == "person"


def test_counter_class_filter():
    counter = ObjectCounter(classes=[0])
    counter.update(tracked(100, 100, tracker_id=1, class_id=7), 0, 0.0)
    assert counter.current_total == 0


def test_counter_reset():
    counter = ObjectCounter()
    counter.update(tracked(100, 100, tracker_id=1), 0, 0.0)
    counter.reset()
    assert counter.unique_total == 0
    assert counter.peak_concurrent == 0
