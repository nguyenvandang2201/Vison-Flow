"""Output sinks: annotated video, a preview window, and structured result logs.

Sinks share one small contract -- ``write(result, frame)`` per frame and
``close()`` at the end -- so the pipeline can fan out to any combination of them
without special cases. :class:`MultiSink` composes several into one.
"""

from __future__ import annotations

import contextlib
import csv
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import IO, Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from ..core.types import FrameResult

__all__ = [
    "Sink",
    "VideoSink",
    "DisplaySink",
    "JSONLSink",
    "EventCSVSink",
    "MultiSink",
]


class Sink(ABC):
    """Consumes one frame's results."""

    #: True when this sink needs the annotated image. The pipeline skips the
    #: whole render pass when no sink wants pixels, which is a large saving on
    #: headless analytics-only runs.
    consumes_frames: bool = False

    @abstractmethod
    def write(self, result: FrameResult, frame: Optional[np.ndarray] = None) -> None:
        """Handle one frame. ``frame`` is the annotated image, when there is one."""

    def close(self) -> None:
        """Flush and release resources."""

    @property
    def should_stop(self) -> bool:
        """True when this sink wants the run to end -- the preview window's quit key."""
        return False

    def __enter__(self) -> "Sink":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


class VideoSink(Sink):
    """Writes annotated frames to a video file.

    The writer is opened lazily on the first frame so its dimensions always
    match what is actually being drawn, even when an annotator adds a side panel
    that changes the frame size.

    Args:
        path: output file. Parent directories are created as needed.
        fps: frame rate to stamp on the output.
        codec: FourCC code. ``mp4v`` is the safest default for ``.mp4``;
            ``avc1`` produces smaller files where the codec is available.
    """

    consumes_frames = True

    def __init__(self, path, fps: float = 30.0, codec: str = "mp4v") -> None:
        import cv2

        self._cv2 = cv2
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self.codec = codec
        self.writer = None
        self.frames_written = 0

    def write(self, result: FrameResult, frame: Optional[np.ndarray] = None) -> None:
        if frame is None:
            return
        if self.writer is None:
            height, width = frame.shape[:2]
            fourcc = self._cv2.VideoWriter_fourcc(*self.codec)
            self.writer = self._cv2.VideoWriter(
                str(self.path), fourcc, self.fps, (width, height)
            )
            if not self.writer.isOpened():
                raise OSError(
                    f"could not open {self.path} for writing with codec {self.codec!r}"
                )
        self.writer.write(frame)
        self.frames_written += 1

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None


class DisplaySink(Sink):
    """Shows frames in a window, with pause and quit keys.

    Keys: ``q`` or ``Esc`` to stop, ``space`` to pause and resume, ``s`` to save
    the current frame next to the window title.
    """

    consumes_frames = True

    def __init__(
        self,
        window_name: str = "VisionFlow",
        scale: float = 1.0,
        snapshot_dir: str = "outputs/snapshots",
    ) -> None:
        import cv2

        self._cv2 = cv2
        self.window_name = window_name
        self.scale = float(scale)
        self.snapshot_dir = Path(snapshot_dir)
        self._stop = False
        self._paused = False
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    def write(self, result: FrameResult, frame: Optional[np.ndarray] = None) -> None:
        if frame is None:
            return
        cv2 = self._cv2

        shown = frame
        if self.scale != 1.0:
            shown = cv2.resize(
                frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA
            )
        cv2.imshow(self.window_name, shown)

        while True:
            key = cv2.waitKey(0 if self._paused else 1) & 0xFF
            if key in (ord("q"), 27):
                self._stop = True
                break
            if key == ord(" "):
                self._paused = not self._paused
                if not self._paused:
                    break
                continue
            if key == ord("s"):
                self._snapshot(frame, result.frame_index)
                continue
            if not self._paused:
                break

    def _snapshot(self, frame: np.ndarray, frame_index: int) -> None:
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        path = self.snapshot_dir / f"frame_{frame_index:06d}.png"
        self._cv2.imwrite(str(path), frame)

    @property
    def should_stop(self) -> bool:
        return self._stop

    def close(self) -> None:
        # Headless builds have no windows to destroy.
        with contextlib.suppress(Exception):
            self._cv2.destroyWindow(self.window_name)


class JSONLSink(Sink):
    """One JSON object per frame: detections, tracks and events.

    JSON Lines rather than a single JSON array so the file stays valid and
    readable while the run is still in progress, and so a long run can be
    streamed instead of buffered.

    Args:
        path: output ``.jsonl`` file.
        include_detections: write the per-object boxes. Turning this off keeps
            only the events and per-frame summary, which is far smaller.
        label_fn: maps class ids to names for readability.
        min_confidence: skip detections below this score.
    """

    def __init__(
        self,
        path,
        include_detections: bool = True,
        label_fn=None,
        min_confidence: float = 0.0,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.include_detections = bool(include_detections)
        self.label_fn = label_fn
        self.min_confidence = float(min_confidence)
        self._file: IO[str] = self.path.open("w", encoding="utf-8")
        self.records_written = 0

    def write(self, result: FrameResult, frame: Optional[np.ndarray] = None) -> None:
        record: Dict[str, Any] = {
            "frame": result.frame_index,
            "timestamp": round(result.timestamp, 3),
            "objects": result.num_objects,
        }
        if result.stats:
            record["stats"] = result.stats
        if result.events:
            record["events"] = [event.to_dict() for event in result.events]

        if self.include_detections and len(result.detections) > 0:
            detections = result.detections
            record["detections"] = [
                {
                    "id": int(detections.tracker_id[i]),
                    "class_id": int(detections.class_id[i]),
                    "label": self.label_fn(int(detections.class_id[i]))
                    if self.label_fn
                    else None,
                    "confidence": round(float(detections.confidence[i]), 3),
                    "bbox": [round(float(v), 1) for v in detections.xyxy[i]],
                }
                for i in range(len(detections))
                if float(detections.confidence[i]) >= self.min_confidence
            ]

        self._file.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.records_written += 1

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


class EventCSVSink(Sink):
    """Appends analytics events to a CSV, one row per event.

    This is the file you open in a spreadsheet: line crossings, zone entries and
    exits, dwell alerts and speed violations, with no per-frame noise.
    """

    FIELDS = [
        "kind",
        "frame_index",
        "timestamp",
        "tracker_id",
        "class_id",
        "label",
        "direction",
        "in_count",
        "out_count",
        "occupancy",
        "dwell_seconds",
        "speed_kmh",
        "state",
    ]

    def __init__(self, path, fields: Optional[Sequence[str]] = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fields = list(fields) if fields else list(self.FIELDS)
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(
            self._file, fieldnames=self.fields, extrasaction="ignore"
        )
        self._writer.writeheader()
        self.rows_written = 0

    def write(self, result: FrameResult, frame: Optional[np.ndarray] = None) -> None:
        for event in result.events:
            self._writer.writerow(event.to_dict())
            self.rows_written += 1
        if result.events:
            self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


class MultiSink(Sink):
    """Fans one frame out to several sinks, closing them all together."""

    def __init__(self, sinks: Iterable[Sink]) -> None:
        self.sinks: List[Sink] = [s for s in sinks if s is not None]

    @property
    def consumes_frames(self) -> bool:
        return any(sink.consumes_frames for sink in self.sinks)

    def write(self, result: FrameResult, frame: Optional[np.ndarray] = None) -> None:
        for sink in self.sinks:
            sink.write(result, frame)

    @property
    def should_stop(self) -> bool:
        return any(sink.should_stop for sink in self.sinks)

    def close(self) -> None:
        errors = []
        for sink in self.sinks:
            try:
                sink.close()
            except Exception as exc:  # keep closing the rest regardless
                errors.append(exc)
        if errors:
            raise errors[0]

    def __len__(self) -> int:
        return len(self.sinks)
