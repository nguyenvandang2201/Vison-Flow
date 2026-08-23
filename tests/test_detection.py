"""Tests for the detector base class, the synthetic backend and the scene."""

from __future__ import annotations

import numpy as np
import pytest

from visionflow.core.types import Detections
from visionflow.detection.base import COCO_CLASSES, BaseDetector
from visionflow.detection.synthetic import SyntheticDetector
from visionflow.utils.scene import SyntheticScene


class FixedDetector(BaseDetector):
    """A detector that always returns the same boxes, for testing the base class."""

    def __init__(self, detections: Detections, **kwargs):
        self._detections = detections
        super().__init__(**kwargs)

    def infer(self, frame):
        return self._detections.copy()


@pytest.fixture
def raw() -> Detections:
    return Detections(
        xyxy=np.array(
            [[10, 10, 50, 90], [60, 10, 200, 200], [0, 0, 4, 4]], dtype=np.float32
        ),
        confidence=np.array([0.9, 0.4, 0.15], dtype=np.float32),
        class_id=np.array([0, 2, 0], dtype=np.int32),
    )


FRAME = np.zeros((240, 320, 3), dtype=np.uint8)


# ---------------------------------------------------------------- base class
def test_call_applies_the_confidence_threshold(raw):
    detector = FixedDetector(raw, confidence_threshold=0.5)
    assert len(detector(FRAME)) == 1


def test_call_applies_the_class_filter(raw):
    detector = FixedDetector(raw, confidence_threshold=0.0, classes=[2])
    result = detector(FRAME)
    assert len(result) == 1
    assert result.class_id[0] == 2


def test_call_applies_the_area_filter(raw):
    detector = FixedDetector(raw, confidence_threshold=0.0, min_box_area=1000)
    assert len(detector(FRAME)) == 2  # the 4x4 box is dropped


def test_call_clips_boxes_to_the_frame():
    detections = Detections(xyxy=np.array([[100, 100, 900, 900]], dtype=np.float32))
    result = FixedDetector(detections, confidence_threshold=0.0)(FRAME)
    assert result.xyxy[0].tolist() == [100.0, 100.0, 320.0, 240.0]


def test_call_does_not_mutate_what_infer_returned(raw):
    detector = FixedDetector(raw, confidence_threshold=0.0)
    detector(FRAME)
    assert len(detector._detections) == 3


def test_default_label_space_is_coco():
    detector = FixedDetector(Detections.empty())
    assert detector.class_names == COCO_CLASSES
    assert detector.label_of(0) == "person"
    assert detector.label_of(2) == "car"


def test_label_of_an_unknown_index_is_generic():
    assert FixedDetector(Detections.empty()).label_of(999) == "class_999"


def test_class_index_looks_names_up():
    detector = FixedDetector(Detections.empty())
    assert detector.class_index("car") == 2
    with pytest.raises(KeyError, match="unknown class name"):
        detector.class_index("dragon")


def test_resolve_classes_accepts_names_and_indices():
    detector = FixedDetector(Detections.empty())
    assert detector.resolve_classes(["person", "car"]) == [0, 2]
    assert detector.resolve_classes([0, "2"]) == [0, 2]
    assert detector.resolve_classes(None) is None


def test_resolve_classes_rejects_unknown_names():
    with pytest.raises(KeyError, match="unknown class"):
        FixedDetector(Detections.empty()).resolve_classes(["dragon"])


def test_warmup_swallows_backend_errors():
    class Broken(BaseDetector):
        def infer(self, frame):
            raise RuntimeError("no model loaded")

    Broken().warmup(width=32, height=32)  # must not raise


def test_custom_class_names_are_used():
    detector = FixedDetector(Detections.empty(), class_names=["cat", "dog"])
    assert detector.label_of(1) == "dog"
    assert detector.resolve_classes(["cat"]) == [0]


# ------------------------------------------------------------------ synthetic
def test_synthetic_detector_returns_boxes_for_visible_actors():
    scene = SyntheticScene(num_actors=4, num_frames=50, seed=1)
    detector = SyntheticDetector(scene=scene, dropout=0.0, jitter=0.0, seed=1)

    detections = detector(np.zeros((scene.height, scene.width, 3), np.uint8))
    truth, _, _ = scene.boxes_at(0)
    assert len(detections) == len(truth)


def test_synthetic_detector_advances_frame_by_frame():
    scene = SyntheticScene(num_actors=3, num_frames=50, seed=2)
    detector = SyntheticDetector(scene=scene, dropout=0.0, jitter=0.0, seed=2)
    frame = np.zeros((scene.height, scene.width, 3), np.uint8)

    first = detector(frame).xyxy.copy()
    detector(frame)
    third = detector(frame).xyxy
    assert not np.allclose(first[0], third[0])  # the scene moved on


def test_synthetic_detector_seek_repositions_the_scene():
    scene = SyntheticScene(num_actors=3, num_frames=50, seed=4)
    detector = SyntheticDetector(scene=scene, dropout=0.0, jitter=0.0, seed=4)
    frame = np.zeros((scene.height, scene.width, 3), np.uint8)

    detector.seek(10)
    boxes = detector(frame).xyxy
    truth, _, _ = scene.boxes_at(10)
    assert np.allclose(np.sort(boxes[:, 0]), np.sort(truth[:, 0]), atol=1e-3)


def test_synthetic_detector_produces_low_confidence_boxes():
    scene = SyntheticScene(num_actors=8, num_frames=200, seed=6)
    detector = SyntheticDetector(scene=scene, low_score_rate=0.5, seed=6)
    frame = np.zeros((scene.height, scene.width, 3), np.uint8)

    scores = np.concatenate([detector(frame).confidence for _ in range(30)])
    assert (scores < 0.4).any(), "no weak detections -- the ByteTrack path is untested"
    assert (scores > 0.6).any()


def test_synthetic_detector_dropout_misses_objects():
    scene = SyntheticScene(num_actors=6, num_frames=200, seed=8)
    strict = SyntheticDetector(scene=scene.clone(), dropout=0.0, seed=8)
    lossy = SyntheticDetector(scene=scene.clone(), dropout=0.9, seed=8)
    frame = np.zeros((scene.height, scene.width, 3), np.uint8)

    strict_total = sum(len(strict(frame)) for _ in range(40))
    lossy_total = sum(len(lossy(frame)) for _ in range(40))
    assert lossy_total < strict_total


def test_synthetic_detector_labels_match_the_scene_classes():
    detector = SyntheticDetector(scene=SyntheticScene(num_actors=2, num_frames=10))
    assert detector.label_of(0) == "person"
    assert detector.label_of(7) == "truck"


# ---------------------------------------------------------------------- scene
def test_scene_is_deterministic():
    a = SyntheticScene(num_actors=5, num_frames=60, seed=12)
    b = SyntheticScene(num_actors=5, num_frames=60, seed=12)
    for frame in (0, 17, 42):
        assert np.allclose(a.boxes_at(frame)[0], b.boxes_at(frame)[0])


def test_scene_clone_matches_the_original():
    scene = SyntheticScene(num_actors=4, num_frames=40, seed=13)
    assert np.allclose(scene.boxes_at(20)[0], scene.clone().boxes_at(20)[0])


def test_actors_stay_inside_the_frame():
    scene = SyntheticScene(width=800, height=600, num_actors=6, num_frames=400, seed=14)
    for frame in range(0, 400, 7):
        boxes, _, _ = scene.boxes_at(frame)
        if len(boxes) == 0:
            continue
        centres_x = (boxes[:, 0] + boxes[:, 2]) / 2
        centres_y = (boxes[:, 1] + boxes[:, 3]) / 2
        assert (centres_x >= 0).all() and (centres_x <= 800).all()
        assert (centres_y >= 0).all() and (centres_y <= 600).all()


def test_actor_ids_are_stable_across_frames():
    scene = SyntheticScene(num_actors=4, num_frames=60, seed=15)
    _, _, ids_a = scene.boxes_at(30)
    _, _, ids_b = scene.boxes_at(31)
    assert set(ids_b) <= set(ids_a) | set(range(4))


def test_some_actors_blink_out_to_simulate_occlusion():
    scene = SyntheticScene(num_actors=6, num_frames=300, seed=16)
    counts = [len(scene.boxes_at(f)[0]) for f in range(300)]
    assert min(counts) < max(counts)


def test_render_produces_a_frame():
    pytest.importorskip("cv2")
    scene = SyntheticScene(width=320, height=240, num_actors=3, num_frames=30, seed=17)
    frame = scene.render(5)
    assert frame.shape == (240, 320, 3)
    assert frame.dtype == np.uint8
    assert frame.any()


def test_boxes_at_a_frame_with_nobody_present():
    scene = SyntheticScene(num_actors=2, num_frames=30, seed=18)
    boxes, classes, ids = scene.boxes_at(-5)  # before anyone is born
    assert len(boxes) == 0 and len(classes) == 0 and len(ids) == 0
