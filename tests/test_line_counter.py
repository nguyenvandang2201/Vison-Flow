"""Tests for directional line counting."""

from __future__ import annotations

import numpy as np
import pytest
from helpers import box_at

from visionflow.analytics.line_counter import LineZone
from visionflow.core.types import Anchor, Detections


def tracked(cx: float, cy: float, tracker_id: int = 1, class_id: int = 0, w=40.0, h=80.0):
    return Detections(
        xyxy=box_at(cx, cy, w, h),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([class_id], dtype=np.int32),
        tracker_id=np.array([tracker_id], dtype=np.int32),
    )


def cross(line: LineZone, ys, cx: float = 200.0, tracker_id: int = 1, class_id: int = 0):
    """Walk one object through a list of y positions."""
    for frame, y in enumerate(ys):
        line.update(tracked(cx, y, tracker_id, class_id), frame, frame / 30.0)


@pytest.fixture
def horizontal() -> LineZone:
    """A horizontal line at y=200, pointing left to right.

    By the documented convention, downwards (increasing y) is ``in``.
    """
    return LineZone(start=(0, 200), end=(400, 200), name="gate")


# ------------------------------------------------------------------ counting
def test_crossing_downwards_counts_once(horizontal):
    cross(horizontal, [100, 140, 260, 300])
    assert (horizontal.in_count, horizontal.out_count) == (1, 0)


def test_crossing_upwards_counts_the_other_way(horizontal):
    cross(horizontal, [300, 260, 140, 100])
    assert (horizontal.in_count, horizontal.out_count) == (0, 1)


def test_a_round_trip_counts_both_directions(horizontal):
    cross(horizontal, [100, 300, 100])
    assert (horizontal.in_count, horizontal.out_count) == (1, 1)
    assert horizontal.net_count == 0


def test_an_object_that_never_crosses_is_not_counted(horizontal):
    cross(horizontal, [100, 110, 120, 130])
    assert (horizontal.in_count, horizontal.out_count) == (0, 0)


def test_flip_reverses_the_direction_labels():
    line = LineZone(start=(0, 200), end=(400, 200), flip=True)
    cross(line, [100, 300])
    assert (line.in_count, line.out_count) == (0, 1)


def test_swapping_the_endpoints_reverses_the_direction():
    forward = LineZone(start=(0, 200), end=(400, 200))
    backward = LineZone(start=(400, 200), end=(0, 200))
    cross(forward, [100, 300])
    cross(backward, [100, 300])
    assert forward.in_count == backward.out_count == 1


# ------------------------------------------------------------ anti-flickering
def test_an_object_hovering_on_the_line_is_not_counted_repeatedly(horizontal):
    """A box straddling the line has anchors on both sides, so it stays undecided."""
    cross(horizontal, [100, 199, 201, 199, 201, 199, 300])
    assert horizontal.in_count + horizontal.out_count == 1


def test_a_single_frame_is_never_a_crossing(horizontal):
    cross(horizontal, [300])
    assert horizontal.in_count + horizontal.out_count == 0


def test_untracked_detections_are_ignored(horizontal):
    for frame, y in enumerate([100, 300]):
        detections = Detections(xyxy=box_at(200, y))  # tracker_id defaults to -1
        horizontal.update(detections, frame, frame / 30.0)
    assert horizontal.in_count + horizontal.out_count == 0


def test_two_objects_are_counted_independently(horizontal):
    cross(horizontal, [100, 300], tracker_id=1)
    cross(horizontal, [100, 300], tracker_id=2)
    assert horizontal.in_count == 2


# --------------------------------------------------------------------- scope
def test_crossings_outside_the_segment_are_ignored():
    line = LineZone(start=(0, 200), end=(100, 200), require_within_segment=True)
    cross(line, [100, 300], cx=500)  # well past the end of the segment
    assert line.in_count + line.out_count == 0


def test_the_infinite_line_mode_counts_them():
    line = LineZone(start=(0, 200), end=(100, 200), require_within_segment=False)
    cross(line, [100, 300], cx=500)
    assert line.in_count == 1


def test_class_filter_restricts_counting():
    line = LineZone(start=(0, 200), end=(400, 200), classes=[0])
    cross(line, [100, 300], tracker_id=1, class_id=0)
    cross(line, [100, 300], tracker_id=2, class_id=7)
    assert line.in_count == 1


def test_per_class_counts_are_tracked():
    line = LineZone(start=(0, 200), end=(400, 200))
    cross(line, [100, 300], tracker_id=1, class_id=0)
    cross(line, [100, 300], tracker_id=2, class_id=2)
    cross(line, [100, 300], tracker_id=3, class_id=2)
    assert line.in_count_per_class == {0: 1, 2: 2}


def test_diagonal_line_counts_correctly():
    line = LineZone(start=(0, 0), end=(400, 400))
    for frame, (x, y) in enumerate([(300, 100), (100, 300)]):
        line.update(tracked(x, y, w=20, h=20), frame, frame / 30.0)
    assert line.in_count + line.out_count == 1


def test_single_anchor_mode_is_supported():
    line = LineZone(
        start=(0, 200), end=(400, 200), triggering_anchors=[Anchor.BOTTOM_CENTER]
    )
    cross(line, [100, 300])
    assert line.in_count == 1


# ------------------------------------------------------------------- output
def test_events_carry_the_direction_and_running_totals(horizontal):
    horizontal.update(tracked(200, 100), 0, 0.0)
    events = horizontal.update(tracked(200, 300), 1, 0.033)
    assert len(events) == 1
    event = events[0].to_dict()
    assert event["kind"] == "line_crossing"
    assert event["direction"] == "in"
    assert event["in_count"] == 1
    assert event["tracker_id"] == 1


def test_stats_summarise_the_counter(horizontal):
    cross(horizontal, [100, 300])
    stats = horizontal.stats()
    assert stats["name"] == "gate"
    assert stats["in"] == 1
    assert stats["net"] == 1


def test_reset_clears_counts_and_history(horizontal):
    cross(horizontal, [100, 300])
    horizontal.reset()
    assert (horizontal.in_count, horizontal.out_count) == (0, 0)
    cross(horizontal, [300, 100])  # history gone, so this is a fresh crossing
    assert horizontal.out_count == 1


def test_degenerate_line_is_rejected():
    with pytest.raises(ValueError, match="two distinct endpoints"):
        LineZone(start=(10, 10), end=(10, 10))


def test_empty_frames_are_safe(horizontal):
    assert horizontal.update(Detections.empty(), 0, 0.0) == []
