"""Colour handling for overlays.

Two rules keep an annotated frame readable at a glance:

* colours are **stable** -- the same track or class always gets the same hue, so
  a viewer can follow one object across a long clip;
* label text picks black or white per-colour by luminance, so a caption never
  goes grey-on-grey over a bright box.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

__all__ = ["Color", "ColorPalette", "DEFAULT_PALETTE", "text_color_for"]

Color = Tuple[int, int, int]  # BGR, the order OpenCV expects

#: A qualitative palette chosen for separability against video, not for pastel
#: charm -- adjacent entries differ in hue *and* in lightness.
_HEX = [
    "#FF6B6B", "#4ECDC4", "#FFD93D", "#6C5CE7", "#00B894",
    "#FF9F43", "#0984E3", "#E84393", "#A29BFE", "#26DE81",
    "#FD79A8", "#00CEC9", "#FDCB6E", "#7158E2", "#55EFC4",
    "#E17055", "#74B9FF", "#D63031", "#81ECEC", "#B2BEC3",
]


def _hex_to_bgr(value: str) -> Color:
    value = value.lstrip("#")
    r, g, b = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


def text_color_for(background: Color) -> Color:
    """Black or white, whichever stays legible on ``background``.

    Uses the Rec. 601 luma coefficients: the eye is far more sensitive to green
    than to blue, so a plain RGB average picks wrong on yellows and purples.
    """
    b, g, r = background
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    return (0, 0, 0) if luma > 140 else (255, 255, 255)


class ColorPalette:
    """A cyclic list of colours indexed by class or track id."""

    def __init__(self, colors: Sequence[Color]) -> None:
        if not colors:
            raise ValueError("a palette needs at least one colour")
        self.colors: List[Color] = [tuple(int(c) for c in color) for color in colors]

    @classmethod
    def from_hex(cls, values: Sequence[str]) -> "ColorPalette":
        return cls([_hex_to_bgr(v) for v in values])

    def by_index(self, index: int) -> Color:
        """Colour for an index, wrapping around the palette."""
        return self.colors[int(index) % len(self.colors)]

    def by_track(self, tracker_id: int, class_id: int = 0) -> Color:
        """Colour for a detection, falling back to its class when untracked."""
        key = tracker_id if tracker_id is not None and tracker_id >= 0 else class_id
        return self.by_index(key)

    def __len__(self) -> int:
        return len(self.colors)

    def __getitem__(self, index: int) -> Color:
        return self.by_index(index)


DEFAULT_PALETTE = ColorPalette.from_hex(_HEX)

#: Semantic colours used by the overlay chrome, kept out of the object palette
#: so a track can never be confused with an alert.
ACCENT = _hex_to_bgr("#00E5FF")
WARNING = _hex_to_bgr("#FFB300")
DANGER = _hex_to_bgr("#FF3B30")
PANEL_BG: Color = (28, 26, 24)
PANEL_FG: Color = (238, 238, 238)
MUTED: Color = (150, 150, 150)
