"""Tests for the palette, annotators and renderer.

Drawing is checked by what changes on the canvas, not by pixel-perfect
comparison: the assertions are about "did anything get drawn in the right
region, and was the frame left the right shape".
"""

from __future__ import annotations

import numpy as np
import pytest

from visionflow.config import VisualizationConfig
from visionflow.core.types import Detections, FrameResult
from visionflow.viz.annotator import (
    BoxAnnotator,
    LabelAnnotator,
    LineZoneAnnotator,
    StatsPanel,
    TraceAnnotator,
    ZoneAnnotator,
)
from visionflow.viz.palette import DEFAULT_PALETTE, ColorPalette, text_color_for
from visionflow.viz.renderer import Renderer

pytest.importorskip("cv2")

from visionflow.analytics.line_counter import LineZone  # noqa: E402
from visionflow.analytics.zone import PolygonZone  # noqa: E402


@pytest.fixture
def frame() -> np.ndarray:
    return np.zeros((240, 320, 3), dtype=np.uint8)


@pytest.fixture
def detections() -> Detections:
    return Detections(
        xyxy=np.array([[40, 60, 100, 180], [180, 40, 240, 160]], dtype=np.float32),
        confidence=np.array([0.9, 0.7], dtype=np.float32),
        class_id=np.array([0, 2], dtype=np.int32),
        tracker_id=np.array([1, 2], dtype=np.int32),
    )


# -------------------------------------------------------------------- palette
def test_palette_is_cyclic():
    palette = ColorPalette([(1, 2, 3), (4, 5, 6)])
    assert palette.by_index(0) == palette.by_index(2) == (1, 2, 3)
    assert palette[3] == (4, 5, 6)


def test_palette_is_stable_per_id():
    assert DEFAULT_PALETTE.by_track(7) == DEFAULT_PALETTE.by_track(7)


def test_untracked_objects_fall_back_to_the_class_colour():
    assert DEFAULT_PALETTE.by_track(-1, class_id=3) == DEFAULT_PALETTE.by_index(3)


def test_an_empty_palette_is_rejected():
    with pytest.raises(ValueError, match="at least one colour"):
        ColorPalette([])


@pytest.mark.parametrize(
    "background,expected",
    [
        ((255, 255, 255), (0, 0, 0)),  # white -> black text
        ((0, 0, 0), (255, 255, 255)),  # black -> white text
        ((0, 255, 255), (0, 0, 0)),  # yellow is bright despite the blue channel
        ((255, 0, 0), (255, 255, 255)),  # pure blue in BGR is dark
    ],
)
def test_text_colour_follows_luminance(background, expected):
    assert text_color_for(background) == expected


# ------------------------------------------------------------------ annotators
def test_box_annotator_draws_in_the_box_region(frame, detections):
    out = BoxAnnotator().annotate(frame.copy(), detections)
    assert out.shape == frame.shape
    assert out[60, 40:100].any()  # top edge of the first box
    assert not out[220:, :].any()  # nothing drawn far below it


def test_box_annotator_corner_mode_leaves_the_middle_clear(frame, detections):
    out = BoxAnnotator(corner_length=10).annotate(frame.copy(), detections)
    top_edge = out[60, 40:100]
    assert top_edge[:10].any()  # corner bracket present
    assert not top_edge[25:35].any()  # middle of the edge is not drawn


def test_box_annotator_fill_tints_the_interior(frame, detections):
    out = BoxAnnotator(fill_opacity=0.5).annotate(frame.copy(), detections)
    assert out[120, 70].any()


def test_box_annotator_on_empty_detections(frame):
    out = BoxAnnotator().annotate(frame.copy(), Detections.empty())
    assert not out.any()


def test_label_annotator_draws_above_the_box(frame, detections):
    out = LabelAnnotator().annotate(frame.copy(), detections, ["car", "bus"])
    assert out[45:60, 40:100].any()  # caption band above y=60


def test_label_annotator_keeps_captions_inside_the_frame(frame):
    detections = Detections(
        xyxy=np.array([[10, 2, 60, 40]], dtype=np.float32),
        tracker_id=np.array([1], dtype=np.int32),
    )
    out = LabelAnnotator().annotate(frame.copy(), detections, ["person"])
    assert out.any()  # drawn inside the box rather than off the top edge


def test_label_annotator_skips_empty_strings(frame, detections):
    out = LabelAnnotator().annotate(frame.copy(), detections, ["", ""])
    assert not out.any()


def test_label_annotator_defaults_to_track_ids(frame, detections):
    assert LabelAnnotator().annotate(frame.copy(), detections).any()


def test_trace_annotator_draws_a_path(frame):
    path = np.array([[10, 10], [50, 50], [90, 90]], dtype=np.float32)
    out = TraceAnnotator().annotate(frame.copy(), {1: path})
    assert out[50, 50].any()


def test_trace_annotator_ignores_single_point_paths(frame):
    out = TraceAnnotator().annotate(frame.copy(), {1: np.array([[10, 10]])})
    assert not out.any()


def test_line_annotator_draws_the_line_and_counts(frame):
    line = LineZone(start=(20, 120), end=(300, 120), name="gate")
    out = LineZoneAnnotator().annotate(frame.copy(), line)
    assert out[120, 160].any()
    assert out[95:115, 130:200].any()  # the caption panel above the midpoint


def test_zone_annotator_draws_the_polygon(frame):
    zone = PolygonZone([[40, 40], [200, 40], [200, 160], [40, 160]], name="lobby")
    out = ZoneAnnotator().annotate(frame.copy(), zone)
    assert out[40, 120].any()  # top edge
    assert out[100, 120].any()  # tinted interior


def test_zone_annotator_switches_colour_when_over_capacity(frame):
    zone = PolygonZone([[40, 40], [200, 40], [200, 160], [40, 160]], max_occupancy=1)
    normal = ZoneAnnotator().annotate(frame.copy(), zone)
    zone.over_capacity = True
    alert = ZoneAnnotator().annotate(frame.copy(), zone)
    assert not np.array_equal(normal, alert)


def test_stats_panel_draws_rows(frame):
    out = StatsPanel(width=200).annotate(frame.copy(), [("FPS", "30.0"), ("Objects", "4")])
    assert out[:120, :210].any()


def test_stats_panel_with_no_rows_is_a_no_op(frame):
    assert not StatsPanel().annotate(frame.copy(), []).any()


def test_stats_panel_can_sit_bottom_right(frame):
    out = StatsPanel(position="bottom_right", width=140).annotate(
        frame.copy(), [("FPS", "30.0")]
    )
    assert out[150:, 150:].any()
    assert not out[:100, :100].any()


# -------------------------------------------------------------------- renderer
def test_renderer_composes_every_layer(frame, detections):
    result = FrameResult(0, 0.0, detections)
    renderer = Renderer(VisualizationConfig(), label_fn={0: "person", 2: "car"}.get)
    line = LineZone(start=(20, 200), end=(300, 200), name="gate")
    zone = PolygonZone([[150, 20], [300, 20], [300, 120], [150, 120]], name="area")

    out = renderer.render(
        frame,
        result,
        lines=[line],
        zones=[zone],
        paths={1: np.array([[20, 200], [60, 190]], dtype=np.float32)},
        stats=[("FPS", "30.0")],
    )
    assert out.shape == frame.shape
    assert out[200, 160].any()  # the line
    assert out[60, 220].any()  # the zone


def test_renderer_can_be_switched_off(frame, detections):
    config = VisualizationConfig(enabled=False)
    out = Renderer(config).render(frame, FrameResult(0, 0.0, detections))
    assert out is frame


def test_renderer_builds_labels_from_the_enabled_fields(detections):
    renderer = Renderer(
        VisualizationConfig(show_confidence=False, show_speed=False),
        label_fn={0: "person", 2: "car"}.get,
    )
    assert renderer.build_labels(detections) == ["#1 person", "#2 car"]


def test_renderer_includes_speed_when_available(detections):
    renderer = Renderer(VisualizationConfig(), label_fn={0: "person", 2: "car"}.get)
    labels = renderer.build_labels(detections, speeds={1: 42.4})
    assert labels[0].endswith("42km/h")
    assert "km/h" not in labels[1]


def test_renderer_label_can_be_track_id_only(detections):
    config = VisualizationConfig(show_class=False, show_confidence=False, show_speed=False)
    assert Renderer(config).build_labels(detections) == ["#1", "#2"]
