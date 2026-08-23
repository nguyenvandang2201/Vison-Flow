"""Tests for the ByteTrack tracker.

The interesting behaviour is not "does it return ids" but "does it return the
*same* id through the situations that break naive trackers": a detector dropout,
a low-confidence stretch, two objects crossing.
"""

from __future__ import annotations

import numpy as np
import pytest
from helpers import as_detections, moving_box

from visionflow.core.types import Detections
from visionflow.tracking.byte_tracker import ByteTrack, TrackState
from visionflow.utils.scene import SyntheticScene


# ----------------------------------------------------------------- lifecycle
def test_a_steady_object_keeps_one_id():
    tracker = ByteTrack()
    ids = set()
    for frame in range(20):
        out = tracker.update(as_detections(moving_box(frame)))
        ids.update(int(t) for t in out.tracker_id)
    assert ids == {1}


def test_first_frame_tracks_are_reported_immediately():
    tracker = ByteTrack()
    out = tracker.update(as_detections(moving_box(0)))
    assert len(out) == 1
    assert out.tracker_id[0] == 1


def test_a_new_object_is_confirmed_on_its_second_frame():
    """Mid-clip arrivals wait one frame, which suppresses single-frame noise."""
    tracker = ByteTrack()
    for frame in range(3):
        tracker.update(as_detections(moving_box(frame)))

    two_boxes = np.vstack([moving_box(3), np.array([[500, 500, 540, 580]])])
    first = tracker.update(as_detections(two_boxes))
    assert len(first) == 1  # the newcomer is still on probation

    two_boxes = np.vstack([moving_box(4), np.array([[502, 500, 542, 580]])])
    second = tracker.update(as_detections(two_boxes))
    assert len(second) == 2
    assert set(second.tracker_id) == {1, 2}


def test_ids_are_not_reused_after_a_track_dies():
    tracker = ByteTrack(lost_track_buffer=2, frame_rate=30)
    for frame in range(5):
        tracker.update(as_detections(moving_box(frame)))
    for _ in range(20):
        tracker.update(Detections.empty())

    tracker.update(as_detections(np.array([[10, 10, 50, 90]])))
    tracker.update(as_detections(np.array([[12, 10, 52, 90]])))
    final = tracker.update(as_detections(np.array([[14, 10, 54, 90]])))
    assert 1 not in set(final.tracker_id)


def test_empty_frames_are_handled():
    tracker = ByteTrack()
    for _ in range(5):
        assert len(tracker.update(Detections.empty())) == 0


def test_reset_clears_everything():
    tracker = ByteTrack()
    for frame in range(5):
        tracker.update(as_detections(moving_box(frame)))
    tracker.reset()

    assert tracker.frame_id == 0
    assert tracker.tracked_tracks == []
    out = tracker.update(as_detections(moving_box(0)))
    assert out.tracker_id[0] == 1


# ------------------------------------------------------------- the ByteTrack
def test_low_confidence_detections_keep_an_existing_track_alive():
    """The whole point of ByteTrack: a weak box rescues an established id."""
    tracker = ByteTrack(track_activation_threshold=0.5, low_detection_threshold=0.1)
    for frame in range(6):
        tracker.update(as_detections(moving_box(frame), score=0.9))

    # Five frames of barely-there detections, as during an occlusion.
    for frame in range(6, 11):
        out = tracker.update(as_detections(moving_box(frame), score=0.2))
        assert list(out.tracker_id) == [1], f"lost the track at frame {frame}"


def test_low_confidence_detections_never_start_a_track():
    tracker = ByteTrack(track_activation_threshold=0.5, low_detection_threshold=0.1)
    for frame in range(10):
        out = tracker.update(as_detections(moving_box(frame), score=0.2))
        assert len(out) == 0
    assert tracker.tracked_tracks == []


def test_track_survives_a_short_detector_dropout():
    tracker = ByteTrack(lost_track_buffer=30, frame_rate=30)
    for frame in range(10):
        tracker.update(as_detections(moving_box(frame)))

    for _ in range(4):
        tracker.update(Detections.empty())

    recovered = tracker.update(as_detections(moving_box(14)))
    assert list(recovered.tracker_id) == [1]


def test_track_is_dropped_after_the_buffer_expires():
    tracker = ByteTrack(lost_track_buffer=5, frame_rate=30)
    for frame in range(10):
        tracker.update(as_detections(moving_box(frame)))
    for _ in range(12):
        tracker.update(Detections.empty())

    out = tracker.update(as_detections(moving_box(22)))
    assert len(out) == 0  # a brand new track, still on probation
    assert 1 not in {t.track_id for t in tracker.tracked_tracks}


def test_lost_track_buffer_scales_with_frame_rate():
    slow = ByteTrack(lost_track_buffer=30, frame_rate=15)
    fast = ByteTrack(lost_track_buffer=30, frame_rate=60)
    assert fast.max_time_lost > slow.max_time_lost


# -------------------------------------------------------------- associations
def test_two_objects_keep_distinct_ids():
    tracker = ByteTrack()
    for frame in range(15):
        boxes = np.vstack(
            [
                moving_box(frame, start=(100, 100), velocity=(5, 0)),
                moving_box(frame, start=(100, 400), velocity=(5, 0)),
            ]
        )
        out = tracker.update(as_detections(boxes))
        if frame >= 1:
            assert len(set(out.tracker_id.tolist())) == 2


def test_per_class_mode_refuses_to_match_across_classes():
    tracker = ByteTrack(per_class=True, minimum_consecutive_frames=1)
    for frame in range(4):
        tracker.update(as_detections(moving_box(frame), class_id=0))

    # Same place, different class: must not inherit the person's id.
    out = tracker.update(as_detections(moving_box(4), class_id=2))
    assert 1 not in set(out.tracker_id.tolist())


def test_class_agnostic_mode_does_match_across_classes():
    tracker = ByteTrack(per_class=False)
    for frame in range(4):
        tracker.update(as_detections(moving_box(frame), class_id=0))
    out = tracker.update(as_detections(moving_box(4), class_id=2))
    assert list(out.tracker_id) == [1]


def test_output_boxes_are_the_detector_boxes_not_the_filter_estimate():
    tracker = ByteTrack()
    tracker.update(as_detections(moving_box(0)))
    box = moving_box(1)
    out = tracker.update(as_detections(box))
    assert np.allclose(out.xyxy, box)


def test_output_preserves_class_and_confidence():
    tracker = ByteTrack()
    tracker.update(as_detections(moving_box(0), score=0.8, class_id=5))
    out = tracker.update(as_detections(moving_box(1), score=0.77, class_id=5))
    assert out.class_id[0] == 5
    assert out.confidence[0] == pytest.approx(0.77)


# ----------------------------------------------------------------- settings
def test_minimum_consecutive_frames_delays_reporting():
    tracker = ByteTrack(minimum_consecutive_frames=4)
    reported = [len(tracker.update(as_detections(moving_box(f)))) for f in range(6)]
    assert reported[:3] == [0, 0, 0]
    assert reported[-1] == 1


def test_invalid_thresholds_are_rejected():
    with pytest.raises(ValueError, match="low_detection_threshold"):
        ByteTrack(track_activation_threshold=0.1, low_detection_threshold=0.5)


def test_active_tracks_are_sorted_by_id():
    tracker = ByteTrack()
    for frame in range(6):
        boxes = np.vstack(
            [
                moving_box(frame, start=(100, 100)),
                moving_box(frame, start=(100, 400)),
                moving_box(frame, start=(100, 600)),
            ]
        )
        tracker.update(as_detections(boxes))
    ids = [t.track_id for t in tracker.active_tracks]
    assert ids == sorted(ids)


# --------------------------------------------------------------- integration
def test_tracks_the_synthetic_scene_without_id_switches():
    """Ground truth is known, so identity errors are measurable, not eyeballed."""
    scene = SyntheticScene(num_actors=6, num_frames=120, seed=3)
    tracker = ByteTrack(track_activation_threshold=0.25, lost_track_buffer=30)

    actor_to_ids = {}
    for frame_index in range(120):
        boxes, class_ids, actor_ids = scene.boxes_at(frame_index)
        detections = Detections(
            xyxy=boxes,
            confidence=np.full(len(boxes), 0.9, dtype=np.float32),
            class_id=class_ids,
        )
        out = tracker.update(detections)

        # Map each output box back to the actor it came from, by exact position.
        for i in range(len(out)):
            match = np.argmin(np.abs(boxes - out.xyxy[i]).sum(axis=1))
            actor_to_ids.setdefault(int(actor_ids[match]), set()).add(
                int(out.tracker_id[i])
            )

    assert len(actor_to_ids) == 6
    switches = sum(len(ids) - 1 for ids in actor_to_ids.values())
    assert switches == 0, f"{switches} id switches: {actor_to_ids}"


def test_track_states_progress_as_expected():
    tracker = ByteTrack(lost_track_buffer=10, frame_rate=30)
    for frame in range(5):
        tracker.update(as_detections(moving_box(frame)))
    assert all(t.state == TrackState.TRACKED for t in tracker.tracked_tracks)

    tracker.update(Detections.empty())
    assert any(t.state == TrackState.LOST for t in tracker.lost_tracks)
