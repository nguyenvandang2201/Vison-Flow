"""Core data containers shared across the pipeline.

Everything downstream of the detector speaks :class:`Detections`: a batched,
NumPy-backed container of axis-aligned boxes plus their scores, classes and
(optionally) tracker ids. Keeping the batch flat rather than using a list of
per-object dataclasses keeps the analytics stage vectorised, which is what
makes 30+ FPS reachable on modest hardware.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = ["Anchor", "Detections", "Event", "FrameResult"]


class Anchor:
    """Named reference points on a bounding box."""

    CENTER = "center"
    TOP_LEFT = "top_left"
    TOP_CENTER = "top_center"
    TOP_RIGHT = "top_right"
    BOTTOM_LEFT = "bottom_left"
    BOTTOM_CENTER = "bottom_center"
    BOTTOM_RIGHT = "bottom_right"
    LEFT_CENTER = "left_center"
    RIGHT_CENTER = "right_center"

    ALL = (
        CENTER,
        TOP_LEFT,
        TOP_CENTER,
        TOP_RIGHT,
        BOTTOM_LEFT,
        BOTTOM_CENTER,
        BOTTOM_RIGHT,
        LEFT_CENTER,
        RIGHT_CENTER,
    )


@dataclass
class Detections:
    """A batch of detections for a single frame.

    Attributes:
        xyxy: (N, 4) float32 array of [x1, y1, x2, y2] in pixels.
        confidence: (N,) float32 array of detection scores in [0, 1].
        class_id: (N,) int32 array of class indices.
        tracker_id: (N,) int32 array of track ids, -1 when untracked.
        data: optional per-detection extras, each value a sequence of length N.
    """

    xyxy: np.ndarray
    confidence: Optional[np.ndarray] = None
    class_id: Optional[np.ndarray] = None
    tracker_id: Optional[np.ndarray] = None
    data: Dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.xyxy = np.asarray(self.xyxy, dtype=np.float32).reshape(-1, 4)
        n = len(self.xyxy)

        if self.confidence is None:
            self.confidence = np.ones(n, dtype=np.float32)
        else:
            self.confidence = np.asarray(self.confidence, dtype=np.float32).reshape(-1)

        if self.class_id is None:
            self.class_id = np.zeros(n, dtype=np.int32)
        else:
            self.class_id = np.asarray(self.class_id, dtype=np.int32).reshape(-1)

        if self.tracker_id is None:
            self.tracker_id = np.full(n, -1, dtype=np.int32)
        else:
            self.tracker_id = np.asarray(self.tracker_id, dtype=np.int32).reshape(-1)

        self.data = {k: np.asarray(v) for k, v in self.data.items()}

        for name, arr in (
            ("confidence", self.confidence),
            ("class_id", self.class_id),
            ("tracker_id", self.tracker_id),
        ):
            if len(arr) != n:
                raise ValueError(f"{name} has length {len(arr)}, expected {n}")
        for name, arr in self.data.items():
            if len(arr) != n:
                raise ValueError(f"data[{name!r}] has length {len(arr)}, expected {n}")

    # ------------------------------------------------------------------ dunder
    def __len__(self) -> int:
        return len(self.xyxy)

    def __bool__(self) -> bool:
        return len(self) > 0

    def __iter__(self) -> Iterator[Tuple[np.ndarray, float, int, int]]:
        for i in range(len(self)):
            yield (
                self.xyxy[i],
                float(self.confidence[i]),
                int(self.class_id[i]),
                int(self.tracker_id[i]),
            )

    def __getitem__(
        self, index: Union[int, slice, np.ndarray, Sequence[int], Sequence[bool]]
    ) -> "Detections":
        if isinstance(index, (int, np.integer)):
            index = np.array([index], dtype=np.int64)
        elif isinstance(index, slice):
            index = np.arange(len(self))[index]
        else:
            index = np.asarray(index)
            if index.dtype == bool:
                if len(index) != len(self):
                    raise IndexError(
                        f"boolean mask of length {len(index)} does not match "
                        f"{len(self)} detections"
                    )
                index = np.flatnonzero(index)
            index = index.astype(np.int64, copy=False)

        return Detections(
            xyxy=self.xyxy[index],
            confidence=self.confidence[index],
            class_id=self.class_id[index],
            tracker_id=self.tracker_id[index],
            data={k: v[index] for k, v in self.data.items()},
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"Detections(n={len(self)})"

    # ---------------------------------------------------------------- builders
    @classmethod
    def empty(cls) -> "Detections":
        """An empty batch, safe to pass anywhere a real batch goes."""
        return cls(
            xyxy=np.empty((0, 4), dtype=np.float32),
            confidence=np.empty(0, dtype=np.float32),
            class_id=np.empty(0, dtype=np.int32),
            tracker_id=np.empty(0, dtype=np.int32),
        )

    @classmethod
    def merge(cls, batches: Sequence["Detections"]) -> "Detections":
        """Concatenate several batches into one."""
        batches = [b for b in batches if len(b) > 0]
        if not batches:
            return cls.empty()
        keys = set(batches[0].data)
        if any(set(b.data) != keys for b in batches):
            raise ValueError("cannot merge Detections with mismatched data keys")
        return cls(
            xyxy=np.concatenate([b.xyxy for b in batches], axis=0),
            confidence=np.concatenate([b.confidence for b in batches]),
            class_id=np.concatenate([b.class_id for b in batches]),
            tracker_id=np.concatenate([b.tracker_id for b in batches]),
            data={k: np.concatenate([b.data[k] for b in batches]) for k in keys},
        )

    def copy(self) -> "Detections":
        return Detections(
            xyxy=self.xyxy.copy(),
            confidence=self.confidence.copy(),
            class_id=self.class_id.copy(),
            tracker_id=self.tracker_id.copy(),
            data={k: v.copy() for k, v in self.data.items()},
        )

    # -------------------------------------------------------------- properties
    @property
    def area(self) -> np.ndarray:
        """(N,) box areas in square pixels."""
        return self.width * self.height

    @property
    def width(self) -> np.ndarray:
        return np.maximum(0.0, self.xyxy[:, 2] - self.xyxy[:, 0])

    @property
    def height(self) -> np.ndarray:
        return np.maximum(0.0, self.xyxy[:, 3] - self.xyxy[:, 1])

    @property
    def is_tracked(self) -> np.ndarray:
        """Boolean mask of detections that carry a real tracker id."""
        return self.tracker_id >= 0

    def anchors(self, anchor: str = Anchor.CENTER) -> np.ndarray:
        """(N, 2) reference points for the requested box anchor."""
        x1, y1, x2, y2 = (self.xyxy[:, i] for i in range(4))
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        table = {
            Anchor.CENTER: (cx, cy),
            Anchor.TOP_LEFT: (x1, y1),
            Anchor.TOP_CENTER: (cx, y1),
            Anchor.TOP_RIGHT: (x2, y1),
            Anchor.BOTTOM_LEFT: (x1, y2),
            Anchor.BOTTOM_CENTER: (cx, y2),
            Anchor.BOTTOM_RIGHT: (x2, y2),
            Anchor.LEFT_CENTER: (x1, cy),
            Anchor.RIGHT_CENTER: (x2, cy),
        }
        if anchor not in table:
            raise ValueError(f"unknown anchor {anchor!r}; expected one of {Anchor.ALL}")
        ax, ay = table[anchor]
        return np.stack([ax, ay], axis=1).astype(np.float32)

    # ----------------------------------------------------------------- filters
    def filter_by_confidence(self, threshold: float) -> "Detections":
        return self[self.confidence >= threshold]

    def filter_by_class(self, classes: Optional[Sequence[int]]) -> "Detections":
        if classes is None:
            return self
        keep = np.isin(self.class_id, np.asarray(list(classes), dtype=np.int32))
        return self[keep]

    def filter_by_area(
        self, min_area: Optional[float] = None, max_area: Optional[float] = None
    ) -> "Detections":
        keep = np.ones(len(self), dtype=bool)
        if min_area is not None:
            keep &= self.area >= min_area
        if max_area is not None:
            keep &= self.area <= max_area
        return self[keep]

    def clip(self, width: int, height: int) -> "Detections":
        """Clamp boxes to the frame, dropping any that end up degenerate."""
        out = self.copy()
        out.xyxy[:, [0, 2]] = np.clip(out.xyxy[:, [0, 2]], 0, width)
        out.xyxy[:, [1, 3]] = np.clip(out.xyxy[:, [1, 3]], 0, height)
        return out[(out.width > 0) & (out.height > 0)]


@dataclass
class Event:
    """A discrete analytics observation worth logging or alerting on."""

    kind: str
    frame_index: int
    timestamp: float
    tracker_id: int = -1
    class_id: int = -1
    label: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "frame_index": self.frame_index,
            "timestamp": round(self.timestamp, 3),
            "tracker_id": self.tracker_id,
            "class_id": self.class_id,
            "label": self.label,
            **self.payload,
        }


@dataclass
class FrameResult:
    """Everything the pipeline produced for one frame."""

    frame_index: int
    timestamp: float
    detections: Detections
    events: List[Event] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)
    frame: Optional[np.ndarray] = None

    @property
    def num_objects(self) -> int:
        return len(self.detections)
