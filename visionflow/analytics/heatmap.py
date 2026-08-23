"""Spatial density accumulation -- where objects actually spend their time.

Each frame every object deposits a small Gaussian splat at its ground anchor
into a float accumulator. An optional decay makes the map forget slowly, which
turns it from a session total into a rolling "where is it busy right now" view.

The splat is precomputed once and pasted with slicing, so the cost per object is
a single small array add rather than a full-frame operation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.types import Anchor, Detections, Event
from .base import Analyzer

__all__ = ["HeatMap"]


def _gaussian_kernel(radius: int, sigma: Optional[float] = None) -> np.ndarray:
    sigma = sigma or max(1.0, radius / 2.0)
    axis = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel_1d = np.exp(-(axis**2) / (2.0 * sigma**2))
    kernel = np.outer(kernel_1d, kernel_1d)
    return (kernel / kernel.max()).astype(np.float32)


class HeatMap(Analyzer):
    """Accumulates an object-density map over the frame.

    Args:
        width: frame width in pixels.
        height: frame height in pixels.
        radius: splat radius in pixels; roughly "how big is an object here".
        anchor: which box point deposits the splat.
        decay: per-frame multiplier in ``(0, 1]``. ``1.0`` accumulates forever;
            ``0.99`` gives a map with a memory of a few hundred frames.
        classes: restrict accumulation to these class ids.
    """

    name = "heatmap"

    def __init__(
        self,
        width: int,
        height: int,
        radius: int = 32,
        anchor: str = Anchor.BOTTOM_CENTER,
        decay: float = 1.0,
        classes: Optional[Sequence[int]] = None,
    ) -> None:
        if not 0.0 < decay <= 1.0:
            raise ValueError(f"decay must be in (0, 1], got {decay}")
        self.width = int(width)
        self.height = int(height)
        self.radius = max(1, int(radius))
        self.anchor = anchor
        self.decay = float(decay)
        self.classes = set(classes) if classes is not None else None

        self._kernel = _gaussian_kernel(self.radius)
        self.reset()

    def reset(self) -> None:
        self.accumulator = np.zeros((self.height, self.width), dtype=np.float32)
        self.frames = 0

    # ----------------------------------------------------------------- update
    def update(
        self, detections: Detections, frame_index: int, timestamp: float
    ) -> List[Event]:
        self.frames += 1
        if self.decay < 1.0:
            self.accumulator *= self.decay

        if len(detections) == 0:
            return []
        if self.classes is not None:
            detections = detections[
                np.isin(detections.class_id, np.asarray(sorted(self.classes), dtype=np.int32))
            ]

        for x, y in detections.anchors(self.anchor):
            self._splat(int(round(x)), int(round(y)))
        return []

    def _splat(self, cx: int, cy: int) -> None:
        """Add the kernel at ``(cx, cy)``, cropping wherever it leaves the frame."""
        r = self.radius
        x1, y1 = max(0, cx - r), max(0, cy - r)
        x2, y2 = min(self.width, cx + r + 1), min(self.height, cy + r + 1)
        if x1 >= x2 or y1 >= y2:
            return

        kx1, ky1 = x1 - (cx - r), y1 - (cy - r)
        kx2, ky2 = kx1 + (x2 - x1), ky1 + (y2 - y1)
        self.accumulator[y1:y2, x1:x2] += self._kernel[ky1:ky2, kx1:kx2]

    # ------------------------------------------------------------------ output
    def normalized(self) -> np.ndarray:
        """The map rescaled to ``[0, 1]``; all zeros when nothing was seen."""
        peak = float(self.accumulator.max())
        if peak <= 0.0:
            return np.zeros_like(self.accumulator)
        return self.accumulator / peak

    def render(
        self,
        frame: np.ndarray,
        alpha: float = 0.5,
        colormap: int = 2,
        threshold: float = 0.05,
    ) -> np.ndarray:
        """Blend the heatmap over a frame.

        Args:
            frame: BGR image to draw on. Not modified.
            alpha: opacity of the overlay at full intensity.
            colormap: an OpenCV colormap constant, ``COLORMAP_JET`` by default.
            threshold: intensities below this stay fully transparent, so cold
                regions show the original frame rather than a blue wash.
        """
        import cv2

        normalized = self.normalized()
        if normalized.max() <= 0.0:
            return frame.copy()

        if normalized.shape != frame.shape[:2]:
            normalized = cv2.resize(normalized, (frame.shape[1], frame.shape[0]))

        colored = cv2.applyColorMap((normalized * 255).astype(np.uint8), colormap)
        # Per-pixel opacity: hot spots opaque, cold ones invisible.
        mask = np.clip((normalized - threshold) / max(1e-6, 1.0 - threshold), 0.0, 1.0)
        mask = (mask * alpha)[:, :, None]
        return (frame * (1.0 - mask) + colored * mask).astype(np.uint8)

    def hotspots(self, top_k: int = 5, cell: int = 64) -> List[Tuple[int, int, float]]:
        """The ``top_k`` busiest cells as ``(x, y, intensity)`` tuples."""
        h, w = self.accumulator.shape
        rows, cols = max(1, h // cell), max(1, w // cell)
        trimmed = self.accumulator[: rows * cell, : cols * cell]
        blocks = trimmed.reshape(rows, cell, cols, cell).sum(axis=(1, 3))

        peak = float(blocks.max())
        if peak <= 0:
            return []
        flat = np.argsort(blocks.ravel())[::-1][:top_k]
        out = []
        for index in flat:
            r, c = divmod(int(index), cols)
            out.append(
                (c * cell + cell // 2, r * cell + cell // 2, float(blocks[r, c] / peak))
            )
        return out

    def stats(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "frames": self.frames,
            "peak_intensity": round(float(self.accumulator.max()), 2),
            "coverage": round(float((self.accumulator > 0).mean()), 4),
        }
