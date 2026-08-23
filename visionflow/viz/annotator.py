"""Frame annotators.

Each annotator does one thing and returns the frame, so they compose:

    frame = boxes.annotate(frame, detections)
    frame = labels.annotate(frame, detections, texts)
    frame = traces.annotate(frame, history)

All of them draw in place on a copy the caller owns; none of them mutate the
detections they are given.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from ..core.types import Detections
from .palette import (
    ACCENT,
    DANGER,
    DEFAULT_PALETTE,
    MUTED,
    PANEL_BG,
    PANEL_FG,
    Color,
    ColorPalette,
    text_color_for,
)

__all__ = [
    "BoxAnnotator",
    "LabelAnnotator",
    "TraceAnnotator",
    "LineZoneAnnotator",
    "ZoneAnnotator",
    "HeatMapAnnotator",
    "StatsPanel",
]

FONT = 0  # cv2.FONT_HERSHEY_SIMPLEX, without importing cv2 at module scope


def _cv2():
    import cv2

    return cv2


def _draw_panel(
    frame: np.ndarray,
    top_left: Tuple[int, int],
    bottom_right: Tuple[int, int],
    color: Color = PANEL_BG,
    opacity: float = 0.88,
    radius: int = 8,
) -> None:
    """A translucent rounded rectangle -- the backdrop for every text overlay.

    Opaque enough that a bright object passing underneath cannot wash the text
    out, but still translucent, so the panel never fully hides the scene.
    """
    cv2 = _cv2()
    x1, y1 = top_left
    x2, y2 = bottom_right
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return

    region = frame[y1:y2, x1:x2]
    backdrop = np.empty_like(region)
    backdrop[:] = color

    if radius > 0:
        mask = np.zeros(region.shape[:2], dtype=np.uint8)
        rh, rw = mask.shape
        r = min(radius, rh // 2, rw // 2)
        cv2.rectangle(mask, (r, 0), (rw - r, rh), 255, -1)
        cv2.rectangle(mask, (0, r), (rw, rh - r), 255, -1)
        for cx, cy in ((r, r), (rw - r, r), (r, rh - r), (rw - r, rh - r)):
            cv2.circle(mask, (cx, cy), r, 255, -1)
        alpha = (mask[:, :, None].astype(np.float32) / 255.0) * opacity
    else:
        alpha = np.full((*region.shape[:2], 1), opacity, dtype=np.float32)

    frame[y1:y2, x1:x2] = (region * (1 - alpha) + backdrop * alpha).astype(np.uint8)


class BoxAnnotator:
    """Draws bounding boxes, coloured per track (or per class when untracked).

    Args:
        palette: colour source.
        thickness: outline thickness in pixels.
        color_by: ``"track"`` or ``"class"``.
        corner_length: when > 0, draw only corner brackets of this length
            instead of a full rectangle -- less visual noise on busy scenes.
        fill_opacity: when > 0, tint the box interior by this much.
    """

    def __init__(
        self,
        palette: ColorPalette = DEFAULT_PALETTE,
        thickness: int = 2,
        color_by: str = "track",
        corner_length: int = 0,
        fill_opacity: float = 0.0,
    ) -> None:
        self.palette = palette
        self.thickness = max(1, int(thickness))
        self.color_by = color_by
        self.corner_length = max(0, int(corner_length))
        self.fill_opacity = float(fill_opacity)

    def color_for(self, tracker_id: int, class_id: int) -> Color:
        if self.color_by == "class":
            return self.palette.by_index(class_id)
        return self.palette.by_track(tracker_id, class_id)

    def annotate(self, frame: np.ndarray, detections: Detections) -> np.ndarray:
        cv2 = _cv2()
        for i in range(len(detections)):
            x1, y1, x2, y2 = (int(round(v)) for v in detections.xyxy[i])
            color = self.color_for(
                int(detections.tracker_id[i]), int(detections.class_id[i])
            )

            if self.fill_opacity > 0:
                region = frame[max(0, y1) : y2, max(0, x1) : x2]
                if region.size:
                    tint = np.empty_like(region)
                    tint[:] = color
                    frame[max(0, y1) : y2, max(0, x1) : x2] = (
                        region * (1 - self.fill_opacity) + tint * self.fill_opacity
                    ).astype(np.uint8)

            if self.corner_length > 0:
                self._draw_corners(frame, (x1, y1, x2, y2), color)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.thickness)
        return frame

    def _draw_corners(
        self, frame: np.ndarray, box: Tuple[int, int, int, int], color: Color
    ) -> None:
        cv2 = _cv2()
        x1, y1, x2, y2 = box
        length = min(self.corner_length, (x2 - x1) // 2, (y2 - y1) // 2)
        if length <= 0:
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.thickness)
            return
        t = self.thickness
        for (cx, cy), (dx, dy) in (
            ((x1, y1), (1, 1)),
            ((x2, y1), (-1, 1)),
            ((x1, y2), (1, -1)),
            ((x2, y2), (-1, -1)),
        ):
            cv2.line(frame, (cx, cy), (cx + dx * length, cy), color, t)
            cv2.line(frame, (cx, cy), (cx, cy + dy * length), color, t)


class LabelAnnotator:
    """Draws a filled caption above each box.

    Falls back to drawing the caption *inside* the box when there is no room
    above it, so objects at the top of the frame stay labelled.
    """

    def __init__(
        self,
        palette: ColorPalette = DEFAULT_PALETTE,
        font_scale: float = 0.45,
        thickness: int = 1,
        padding: int = 4,
        color_by: str = "track",
    ) -> None:
        self.palette = palette
        self.font_scale = float(font_scale)
        self.thickness = max(1, int(thickness))
        self.padding = max(0, int(padding))
        self.color_by = color_by

    def annotate(
        self,
        frame: np.ndarray,
        detections: Detections,
        labels: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        cv2 = _cv2()
        if labels is None:
            labels = [
                f"#{int(tid)}" if tid >= 0 else "" for tid in detections.tracker_id
            ]

        frame_h, frame_w = frame.shape[:2]
        for i, text in enumerate(labels):
            if not text:
                continue
            x1, y1, x2, _ = (int(round(v)) for v in detections.xyxy[i])
            class_id = int(detections.class_id[i])
            tracker_id = int(detections.tracker_id[i])
            color = (
                self.palette.by_index(class_id)
                if self.color_by == "class"
                else self.palette.by_track(tracker_id, class_id)
            )

            (tw, th), baseline = cv2.getTextSize(
                text, FONT, self.font_scale, self.thickness
            )
            box_w = tw + 2 * self.padding
            box_h = th + baseline + 2 * self.padding

            top = y1 - box_h
            if top < 0:
                top = y1  # no room above: sit the caption inside the box
            left = min(max(0, x1), max(0, frame_w - box_w))
            bottom = min(frame_h, top + box_h)

            cv2.rectangle(frame, (left, top), (left + box_w, bottom), color, -1)
            cv2.putText(
                frame,
                text,
                (left + self.padding, bottom - baseline - self.padding + 1),
                FONT,
                self.font_scale,
                text_color_for(color),
                self.thickness,
                cv2.LINE_AA,
            )
        return frame


class TraceAnnotator:
    """Draws the recent path of each track, fading towards the oldest point."""

    def __init__(
        self,
        palette: ColorPalette = DEFAULT_PALETTE,
        thickness: int = 2,
        max_points: int = 40,
        fade: bool = True,
    ) -> None:
        self.palette = palette
        self.thickness = max(1, int(thickness))
        self.max_points = max(2, int(max_points))
        self.fade = bool(fade)

    def annotate(
        self, frame: np.ndarray, paths: Dict[int, np.ndarray]
    ) -> np.ndarray:
        cv2 = _cv2()
        for tracker_id, path in paths.items():
            points = np.asarray(path)[-self.max_points :]
            if len(points) < 2:
                continue
            color = self.palette.by_index(tracker_id)
            for j in range(1, len(points)):
                p0 = (int(points[j - 1][0]), int(points[j - 1][1]))
                p1 = (int(points[j][0]), int(points[j][1]))
                if self.fade:
                    weight = j / len(points)
                    shade = tuple(int(c * (0.25 + 0.75 * weight)) for c in color)
                else:
                    shade = color
                cv2.line(frame, p0, p1, shade, self.thickness, cv2.LINE_AA)
        return frame


class LineZoneAnnotator:
    """Draws a counting line with its in/out totals at the endpoints."""

    def __init__(
        self,
        color: Color = ACCENT,
        thickness: int = 2,
        font_scale: float = 0.5,
        show_counts: bool = True,
        in_text: str = "IN",
        out_text: str = "OUT",
    ) -> None:
        self.color = color
        self.thickness = max(1, int(thickness))
        self.font_scale = float(font_scale)
        self.show_counts = bool(show_counts)
        self.in_text = in_text
        self.out_text = out_text

    def annotate(self, frame: np.ndarray, line_zone) -> np.ndarray:
        cv2 = _cv2()
        start = tuple(int(v) for v in line_zone.start)
        end = tuple(int(v) for v in line_zone.end)

        cv2.line(frame, start, end, self.color, self.thickness, cv2.LINE_AA)
        for point in (start, end):
            cv2.circle(frame, point, self.thickness + 3, self.color, -1)
            cv2.circle(frame, point, self.thickness + 3, (255, 255, 255), 1)

        if not self.show_counts:
            return frame

        mid = ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2)
        caption = (
            f"{line_zone.name}  "
            f"{self.in_text} {line_zone.in_count}  "
            f"{self.out_text} {line_zone.out_count}"
        )
        (tw, th), baseline = cv2.getTextSize(caption, FONT, self.font_scale, 1)
        x = mid[0] - tw // 2 - 8
        y = mid[1] - th - 16

        _draw_panel(frame, (x, y), (x + tw + 16, y + th + baseline + 10))
        cv2.putText(
            frame,
            caption,
            (x + 8, y + th + 4),
            FONT,
            self.font_scale,
            PANEL_FG,
            1,
            cv2.LINE_AA,
        )
        return frame


class ZoneAnnotator:
    """Draws a polygon zone, tinted and captioned with its occupancy."""

    def __init__(
        self,
        color: Color = ACCENT,
        alert_color: Color = DANGER,
        thickness: int = 2,
        fill_opacity: float = 0.16,
        font_scale: float = 0.5,
        show_stats: bool = True,
    ) -> None:
        self.color = color
        self.alert_color = alert_color
        self.thickness = max(1, int(thickness))
        self.fill_opacity = float(fill_opacity)
        self.font_scale = float(font_scale)
        self.show_stats = bool(show_stats)

    def annotate(self, frame: np.ndarray, zone) -> np.ndarray:
        cv2 = _cv2()
        polygon = zone.polygon.astype(np.int32).reshape(-1, 1, 2)
        color = self.alert_color if getattr(zone, "over_capacity", False) else self.color

        if self.fill_opacity > 0:
            overlay = frame.copy()
            cv2.fillPoly(overlay, [polygon], color)
            cv2.addWeighted(
                overlay, self.fill_opacity, frame, 1 - self.fill_opacity, 0, frame
            )
        cv2.polylines(frame, [polygon], True, color, self.thickness, cv2.LINE_AA)

        if not self.show_stats:
            return frame

        caption = f"{zone.name}: {zone.current_count}"
        if getattr(zone, "max_occupancy", None):
            caption += f"/{zone.max_occupancy}"
        if zone.unique_count:
            caption += f"  total {zone.unique_count}"

        cx, cy = (int(v) for v in zone.centroid)
        (tw, th), baseline = cv2.getTextSize(caption, FONT, self.font_scale, 1)
        x, y = cx - tw // 2 - 8, cy - th // 2 - 6

        _draw_panel(frame, (x, y), (x + tw + 16, y + th + baseline + 10))
        cv2.putText(
            frame,
            caption,
            (x + 8, y + th + 4),
            FONT,
            self.font_scale,
            PANEL_FG if not getattr(zone, "over_capacity", False) else self.alert_color,
            1,
            cv2.LINE_AA,
        )
        return frame


class HeatMapAnnotator:
    """Blends a :class:`~visionflow.analytics.heatmap.HeatMap` over the frame."""

    def __init__(self, opacity: float = 0.45, colormap: int = 2, threshold: float = 0.06):
        self.opacity = float(opacity)
        self.colormap = int(colormap)
        self.threshold = float(threshold)

    def annotate(self, frame: np.ndarray, heatmap) -> np.ndarray:
        return heatmap.render(
            frame, alpha=self.opacity, colormap=self.colormap, threshold=self.threshold
        )


class StatsPanel:
    """The corner HUD: throughput, object counts and per-analyzer totals."""

    def __init__(
        self,
        position: str = "top_left",
        font_scale: float = 0.48,
        width: int = 260,
        line_height: int = 22,
        title: str = "VisionFlow",
    ) -> None:
        self.position = position
        self.font_scale = float(font_scale)
        self.width = int(width)
        self.line_height = int(line_height)
        self.title = title

    def annotate(self, frame: np.ndarray, lines: Sequence[Tuple[str, str]]) -> np.ndarray:
        """Draw ``(label, value)`` rows, with the label muted and the value bright."""
        cv2 = _cv2()
        rows = list(lines)
        if not rows:
            return frame

        pad = 12
        height = pad * 2 + self.line_height * (len(rows) + 1)
        frame_h, frame_w = frame.shape[:2]
        margin = 14

        x = frame_w - self.width - margin if "right" in self.position else margin
        y = margin if "top" in self.position else frame_h - height - margin

        _draw_panel(frame, (x, y), (x + self.width, y + height))

        cv2.putText(
            frame,
            self.title,
            (x + pad, y + pad + 14),
            FONT,
            self.font_scale + 0.06,
            ACCENT,
            1,
            cv2.LINE_AA,
        )
        cv2.line(
            frame,
            (x + pad, y + pad + 22),
            (x + self.width - pad, y + pad + 22),
            (70, 70, 70),
            1,
        )

        for i, (label, value) in enumerate(rows):
            row_y = y + pad + self.line_height * (i + 1) + 20
            cv2.putText(
                frame, label, (x + pad, row_y), FONT, self.font_scale, MUTED, 1, cv2.LINE_AA
            )
            (vw, _), _ = cv2.getTextSize(str(value), FONT, self.font_scale, 1)
            cv2.putText(
                frame,
                str(value),
                (x + self.width - pad - vw, row_y),
                FONT,
                self.font_scale,
                PANEL_FG,
                1,
                cv2.LINE_AA,
            )
        return frame
