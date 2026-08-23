"""Composes the annotators into a single overlay pass.

The pipeline hands the renderer a frame plus whatever analytics objects are
active; the renderer decides the draw order. That order matters: the heatmap
goes underneath everything, traces sit below boxes so they never obscure an
object, and the stats panel is drawn last so it is never covered.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import VisualizationConfig
from ..core.types import Detections, FrameResult
from .annotator import (
    BoxAnnotator,
    HeatMapAnnotator,
    LabelAnnotator,
    LineZoneAnnotator,
    StatsPanel,
    TraceAnnotator,
    ZoneAnnotator,
)
from .palette import DEFAULT_PALETTE, ColorPalette

__all__ = ["Renderer"]


class Renderer:
    """Draws one annotated frame from a :class:`FrameResult`.

    Args:
        config: which layers to draw and how.
        label_fn: maps a class id to a display name.
        palette: colour source shared by every layer.
    """

    def __init__(
        self,
        config: Optional[VisualizationConfig] = None,
        label_fn: Optional[Callable[[int], str]] = None,
        palette: ColorPalette = DEFAULT_PALETTE,
    ) -> None:
        self.config = config or VisualizationConfig()
        self.label_fn = label_fn or (lambda class_id: f"class_{class_id}")
        self.palette = palette

        self.boxes = BoxAnnotator(
            palette=palette,
            thickness=self.config.box_thickness,
            color_by=self.config.color_by,
            corner_length=self.config.corner_length,
            fill_opacity=self.config.fill_opacity,
        )
        self.labels = LabelAnnotator(
            palette=palette,
            font_scale=self.config.font_scale,
            color_by=self.config.color_by,
        )
        self.traces = TraceAnnotator(
            palette=palette, max_points=self.config.trace_length
        )
        self.line_annotator = LineZoneAnnotator()
        self.zone_annotator = ZoneAnnotator()
        self.heatmap_annotator = HeatMapAnnotator()
        self.stats_panel = StatsPanel()

    # ---------------------------------------------------------------- labels
    def build_labels(
        self, detections: Detections, speeds: Optional[Dict[int, float]] = None
    ) -> List[str]:
        """Compose the per-object caption from the enabled fields."""
        cfg = self.config
        labels: List[str] = []
        for i in range(len(detections)):
            parts: List[str] = []
            tracker_id = int(detections.tracker_id[i])

            if cfg.show_track_id and tracker_id >= 0:
                parts.append(f"#{tracker_id}")
            if cfg.show_class:
                parts.append(self.label_fn(int(detections.class_id[i])))
            if cfg.show_confidence:
                parts.append(f"{float(detections.confidence[i]):.2f}")
            if cfg.show_speed and speeds:
                speed = speeds.get(tracker_id)
                if speed is not None:
                    parts.append(f"{speed:.0f}km/h")
            labels.append(" ".join(parts))
        return labels

    # ---------------------------------------------------------------- render
    def render(
        self,
        frame: np.ndarray,
        result: FrameResult,
        lines: Sequence = (),
        zones: Sequence = (),
        heatmap=None,
        speeds: Optional[Dict[int, float]] = None,
        paths: Optional[Dict[int, np.ndarray]] = None,
        stats: Sequence[Tuple[str, str]] = (),
    ) -> np.ndarray:
        """Return an annotated copy of ``frame``."""
        cfg = self.config
        if not cfg.enabled:
            return frame

        canvas = frame.copy()

        if cfg.heatmap and heatmap is not None:
            canvas = self.heatmap_annotator.annotate(canvas, heatmap)

        if cfg.zones:
            for zone in zones:
                canvas = self.zone_annotator.annotate(canvas, zone)

        if cfg.traces and paths:
            canvas = self.traces.annotate(canvas, paths)

        if cfg.boxes:
            canvas = self.boxes.annotate(canvas, result.detections)

        if cfg.labels:
            canvas = self.labels.annotate(
                canvas, result.detections, self.build_labels(result.detections, speeds)
            )

        if cfg.lines:
            for line in lines:
                canvas = self.line_annotator.annotate(canvas, line)

        if cfg.stats_panel and stats:
            canvas = self.stats_panel.annotate(canvas, stats)

        return canvas
