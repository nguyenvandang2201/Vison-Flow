"""Tests for the Detections container."""

from __future__ import annotations

import numpy as np
import pytest

from visionflow.core.types import Anchor, Detections, Event, FrameResult


def test_defaults_are_filled_in():
    det = Detections(xyxy=np.array([[0, 0, 10, 10], [5, 5, 15, 15]]))
    assert len(det) == 2
    assert np.allclose(det.confidence, 1.0)
    assert np.all(det.class_id == 0)
    assert np.all(det.tracker_id == -1)
    assert not det.is_tracked.any()


def test_empty_batch_is_falsy_and_safe():
    det = Detections.empty()
    assert len(det) == 0
    assert not det
    assert det.area.shape == (0,)
    assert det.anchors().shape == (0, 2)
    assert len(det.filter_by_confidence(0.5)) == 0


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError, match="confidence"):
        Detections(xyxy=np.zeros((2, 4)), confidence=np.array([0.5]))


def test_integer_index_returns_a_batch_of_one(detections):
    single = detections[1]
    assert len(single) == 1
    assert single.class_id[0] == 2


def test_boolean_mask_indexing(detections):
    high = detections[detections.confidence > 0.5]
    assert len(high) == 2
    assert np.allclose(high.confidence, [0.9, 0.75])


def test_boolean_mask_of_wrong_length_raises(detections):
    with pytest.raises(IndexError, match="does not match"):
        detections[np.array([True, False])]


def test_slicing_preserves_all_fields(detections):
    sliced = detections[1:3]
    assert len(sliced) == 2
    assert list(sliced.tracker_id) == [2, 3]


def test_area_width_height(detections):
    assert detections.width[0] == pytest.approx(40)
    assert detections.height[0] == pytest.approx(80)
    assert detections.area[0] == pytest.approx(3200)


def test_degenerate_box_has_zero_area():
    det = Detections(xyxy=np.array([[10, 10, 5, 5]]))  # x2 < x1
    assert det.area[0] == 0.0


@pytest.mark.parametrize(
    "anchor,expected",
    [
        (Anchor.CENTER, (30.0, 50.0)),
        (Anchor.TOP_LEFT, (10.0, 10.0)),
        (Anchor.BOTTOM_RIGHT, (50.0, 90.0)),
        (Anchor.BOTTOM_CENTER, (30.0, 90.0)),
        (Anchor.LEFT_CENTER, (10.0, 50.0)),
    ],
)
def test_anchors(detections, anchor, expected):
    point = detections.anchors(anchor)[0]
    assert point == pytest.approx(expected)


def test_unknown_anchor_raises(detections):
    with pytest.raises(ValueError, match="unknown anchor"):
        detections.anchors("middle-ish")


def test_filter_by_class(detections):
    people = detections.filter_by_class([0])
    assert len(people) == 2
    assert set(people.class_id) == {0}
    assert len(detections.filter_by_class(None)) == 4


def test_filter_by_area(detections):
    assert len(detections.filter_by_area(min_area=5000)) == 2
    assert len(detections.filter_by_area(max_area=3300)) == 2


def test_clip_drops_boxes_outside_the_frame():
    det = Detections(
        xyxy=np.array([[-50, -50, -10, -10], [10, 10, 200, 200]], dtype=np.float32)
    )
    clipped = det.clip(width=100, height=100)
    assert len(clipped) == 1
    assert np.allclose(clipped.xyxy[0], [10, 10, 100, 100])


def test_merge_concatenates(detections):
    merged = Detections.merge([detections, detections])
    assert len(merged) == 8
    assert merged.xyxy.shape == (8, 4)


def test_merge_ignores_empty_batches(detections):
    merged = Detections.merge([Detections.empty(), detections, Detections.empty()])
    assert len(merged) == len(detections)


def test_merge_of_nothing_is_empty():
    assert len(Detections.merge([])) == 0


def test_copy_is_independent(detections):
    clone = detections.copy()
    clone.xyxy[0, 0] = 999
    assert detections.xyxy[0, 0] == 10


def test_data_payload_follows_indexing():
    det = Detections(
        xyxy=np.zeros((3, 4)),
        data={"speed": np.array([1.0, 2.0, 3.0])},
    )
    subset = det[[0, 2]]
    assert list(subset.data["speed"]) == [1.0, 3.0]


def test_data_payload_length_is_checked():
    with pytest.raises(ValueError, match="data\\['speed'\\]"):
        Detections(xyxy=np.zeros((3, 4)), data={"speed": np.array([1.0])})


def test_iteration_yields_tuples(detections):
    rows = list(detections)
    assert len(rows) == 4
    box, score, class_id, tracker_id = rows[0]
    assert box.shape == (4,)
    assert score == pytest.approx(0.9)
    assert (class_id, tracker_id) == (0, 1)


def test_event_serialises_payload():
    event = Event(
        kind="line_crossing",
        frame_index=10,
        timestamp=0.3333,
        tracker_id=4,
        payload={"direction": "in"},
    )
    data = event.to_dict()
    assert data["kind"] == "line_crossing"
    assert data["timestamp"] == 0.333
    assert data["direction"] == "in"


def test_frame_result_counts_objects(detections):
    result = FrameResult(frame_index=0, timestamp=0.0, detections=detections)
    assert result.num_objects == 4
    assert result.events == []
