"""Tests for polygon zone monitoring."""

from __future__ import annotations

import numpy as np
import pytest
from helpers import box_at

from visionflow.analytics.zone import PolygonZone
from visionflow.core.types import Anchor, Detections

SQUARE = [[100, 100], [300, 100], [300, 300], [100, 300]]


def tracked(*positions, class_id=0, size=(40.0, 80.0)):
    """Detections for objects at the given ``(cx, cy, tracker_id)`` triples."""
    boxes = np.vstack([box_at(cx, cy, *size) for cx, cy, _ in positions])
    return Detections(
        xyxy=boxes,
        confidence=np.full(len(positions), 0.9, dtype=np.float32),
        class_id=np.full(len(positions), class_id, dtype=np.int32),
        tracker_id=np.array([tid for _, _, tid in positions], dtype=np.int32),
    )


@pytest.fixture
def zone() -> PolygonZone:
    return PolygonZone(SQUARE, name="lobby", anchor=Anchor.CENTER)


# ----------------------------------------------------------------- occupancy
def test_object_inside_is_counted(zone):
    zone.update(tracked((200, 200, 1)), 0, 0.0)
    assert zone.current_count == 1


def test_object_outside_is_not_counted(zone):
    zone.update(tracked((500, 500, 1)), 0, 0.0)
    assert zone.current_count == 0


def test_occupancy_reflects_the_current_frame_only(zone):
    zone.update(tracked((200, 200, 1), (250, 250, 2)), 0, 0.0)
    assert zone.current_count == 2
    zone.update(tracked((500, 500, 1)), 1, 0.033)
    assert zone.current_count == 0


def test_peak_occupancy_is_remembered(zone):
    zone.update(tracked((150, 150, 1), (200, 200, 2), (250, 250, 3)), 0, 0.0)
    zone.update(tracked((150, 150, 1)), 1, 0.033)
    assert zone.current_count == 1
    assert zone.peak_occupancy == 3


def test_anchor_choice_changes_membership():
    """A box whose centre is inside but whose feet are below the zone."""
    detections = Detections(
        xyxy=box_at(200, 280, w=40, h=80),  # centre y=280 inside, bottom y=320 outside
        tracker_id=np.array([1], dtype=np.int32),
    )
    centre_zone = PolygonZone(SQUARE, anchor=Anchor.CENTER)
    feet_zone = PolygonZone(SQUARE, anchor=Anchor.BOTTOM_CENTER)

    centre_zone.update(detections, 0, 0.0)
    feet_zone.update(detections, 0, 0.0)
    assert centre_zone.current_count == 1
    assert feet_zone.current_count == 0


def test_class_filter_restricts_the_zone():
    zone = PolygonZone(SQUARE, anchor=Anchor.CENTER, classes=[0])
    zone.update(tracked((200, 200, 1), class_id=0), 0, 0.0)
    assert zone.current_count == 1
    zone.update(tracked((200, 200, 2), class_id=7), 1, 0.033)
    assert zone.current_count == 0


def test_contains_and_filter_agree(zone):
    detections = tracked((200, 200, 1), (500, 500, 2))
    mask = zone.contains(detections)
    assert list(mask) == [True, False]
    assert len(zone.filter(detections)) == 1


# --------------------------------------------------------------------- visits
def test_unique_count_does_not_grow_while_an_object_stays(zone):
    for frame in range(10):
        zone.update(tracked((200, 200, 1)), frame, frame / 30.0)
    assert zone.unique_count == 1


def test_unique_count_grows_per_distinct_track(zone):
    zone.update(tracked((200, 200, 1)), 0, 0.0)
    zone.update(tracked((200, 200, 1), (250, 250, 2)), 1, 0.033)
    assert zone.unique_count == 2


def test_entering_emits_an_event(zone):
    events = zone.update(tracked((200, 200, 1)), 0, 0.0)
    assert [e.kind for e in events] == ["zone_enter"]
    assert events[0].tracker_id == 1


def test_leaving_emits_an_exit_event_after_the_grace_period():
    zone = PolygonZone(SQUARE, anchor=Anchor.CENTER, exit_grace_frames=2)
    zone.update(tracked((200, 200, 1)), 0, 0.0)

    kinds = []
    for frame in range(1, 6):
        kinds += [e.kind for e in zone.update(tracked((500, 500, 1)), frame, frame / 30.0)]
    assert kinds == ["zone_exit"]


def test_a_brief_dropout_does_not_close_the_visit():
    zone = PolygonZone(SQUARE, anchor=Anchor.CENTER, exit_grace_frames=5)
    zone.update(tracked((200, 200, 1)), 0, 0.0)
    for frame in range(1, 4):
        zone.update(Detections.empty(), frame, frame / 30.0)
    events = zone.update(tracked((200, 200, 1)), 4, 4 / 30.0)

    assert [e.kind for e in events] == []  # still the same visit
    assert zone.unique_count == 1


def test_untracked_detections_count_towards_occupancy_but_not_visits(zone):
    detections = Detections(xyxy=box_at(200, 200))  # no tracker id
    events = zone.update(detections, 0, 0.0)
    assert zone.current_count == 1
    assert zone.unique_count == 0
    assert events == []


def test_completed_visits_record_their_duration():
    zone = PolygonZone(SQUARE, anchor=Anchor.CENTER, exit_grace_frames=0)
    for frame in range(31):
        zone.update(tracked((200, 200, 1)), frame, frame / 30.0)
    zone.update(tracked((500, 500, 1)), 31, 31 / 30.0)
    zone.update(tracked((500, 500, 1)), 32, 32 / 30.0)

    assert len(zone.completed_visits) == 1
    assert zone.completed_visits[0].duration == pytest.approx(1.0, abs=0.05)
    assert zone.average_dwell == pytest.approx(1.0, abs=0.05)


# --------------------------------------------------------------------- alerts
def test_dwell_alert_fires_once_past_the_threshold():
    zone = PolygonZone(SQUARE, anchor=Anchor.CENTER, dwell_alert_seconds=1.0)
    kinds = []
    for frame in range(120):
        kinds += [e.kind for e in zone.update(tracked((200, 200, 1)), frame, frame / 30.0)]
    assert kinds.count("zone_dwell") == 1


def test_dwell_alert_carries_the_elapsed_time():
    zone = PolygonZone(SQUARE, anchor=Anchor.CENTER, dwell_alert_seconds=0.5)
    event = None
    for frame in range(60):
        for candidate in zone.update(tracked((200, 200, 1)), frame, frame / 30.0):
            if candidate.kind == "zone_dwell":
                event = candidate
    assert event is not None
    assert event.payload["dwell_seconds"] >= 0.5


def test_capacity_alert_fires_on_exceed_and_clear():
    zone = PolygonZone(SQUARE, anchor=Anchor.CENTER, max_occupancy=1)
    events = zone.update(tracked((150, 150, 1)), 0, 0.0)
    assert [e.kind for e in events] == ["zone_enter"]  # at capacity, not over it

    events = zone.update(tracked((150, 150, 1), (250, 250, 2)), 1, 0.033)
    assert [e.payload["state"] for e in events if e.kind == "zone_capacity"] == ["exceeded"]
    assert zone.over_capacity

    events = zone.update(tracked((150, 150, 1)), 2, 0.067)
    assert [e.payload["state"] for e in events if e.kind == "zone_capacity"] == ["cleared"]
    assert not zone.over_capacity


def test_capacity_alert_does_not_repeat_every_frame():
    zone = PolygonZone(SQUARE, anchor=Anchor.CENTER, max_occupancy=1)
    kinds = []
    for frame in range(10):
        kinds += [
            e.kind
            for e in zone.update(tracked((150, 150, 1), (250, 250, 2)), frame, frame / 30.0)
        ]
    assert kinds.count("zone_capacity") == 1


# --------------------------------------------------------------------- shape
def test_polygon_geometry_is_precomputed(zone):
    assert zone.area == pytest.approx(40000.0)
    assert zone.centroid == pytest.approx((200.0, 200.0))


def test_a_two_point_polygon_is_rejected():
    with pytest.raises(ValueError, match="at least 3 vertices"):
        PolygonZone([[0, 0], [10, 10]])


def test_stats_summarise_the_zone(zone):
    zone.update(tracked((200, 200, 1)), 0, 0.0)
    stats = zone.stats()
    assert stats["name"] == "lobby"
    assert stats["occupancy"] == 1
    assert stats["unique"] == 1


def test_reset_clears_the_zone(zone):
    zone.update(tracked((200, 200, 1)), 0, 0.0)
    zone.reset()
    assert zone.current_count == 0
    assert zone.unique_count == 0
    assert zone.active_visits == {}


def test_empty_frames_are_safe(zone):
    assert zone.update(Detections.empty(), 0, 0.0) == []
    assert zone.current_count == 0
