"""Frame sources: video files, cameras, RTSP streams, image folders, demos.

Every source yields ``(frame_index, timestamp, frame)`` and reports its own
geometry, so the rest of the pipeline never needs to know where the pixels came
from. Timestamps come from the media clock for recorded input and from the wall
clock for live input -- that distinction matters, because speed and dwell
figures are wrong if a dropped RTSP frame silently shortens elapsed time.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import numpy as np

__all__ = [
    "FrameSource",
    "VideoSource",
    "ImageFolderSource",
    "SyntheticSource",
    "create_source",
]

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
STREAM_PREFIXES = ("rtsp://", "rtmp://", "http://", "https://", "udp://", "tcp://")


class FrameSource(ABC):
    """A stream of frames with known geometry and timing."""

    width: int = 0
    height: int = 0
    fps: float = 30.0
    frame_count: int = 0  # 0 when unknown, as for a live camera
    is_live: bool = False

    @abstractmethod
    def __iter__(self) -> Iterator[Tuple[int, float, np.ndarray]]:
        """Yield ``(frame_index, timestamp_seconds, bgr_frame)``."""

    def close(self) -> None:
        """Release any underlying handles."""

    def __enter__(self) -> "FrameSource":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    @property
    def resolution(self) -> Tuple[int, int]:
        return self.width, self.height

    def describe(self) -> str:
        length = f"{self.frame_count} frames" if self.frame_count else "live"
        return f"{self.width}x{self.height} @ {self.fps:.1f} FPS, {length}"


class VideoSource(FrameSource):
    """OpenCV-backed source for files, webcams and network streams.

    Args:
        path: file path, integer camera index, or stream URL.
        stride: process every Nth frame. ``2`` halves the work at the cost of
            temporal resolution -- the tracker is told about the change so its
            motion model and lost-track buffer stay correct.
        start_frame: seek here before reading (recorded sources only).
        max_frames: stop after this many *yielded* frames.
        reconnect_attempts: for live sources, how many times to reopen the
            stream after a read failure before giving up.
        buffer_size: OpenCV capture queue length. ``1`` keeps a live stream on
            the newest frame instead of falling behind into the backlog.
    """

    def __init__(
        self,
        path,
        stride: int = 1,
        start_frame: int = 0,
        max_frames: Optional[int] = None,
        reconnect_attempts: int = 3,
        buffer_size: Optional[int] = None,
    ) -> None:
        import cv2

        self._cv2 = cv2
        self.path = path
        self.stride = max(1, int(stride))
        self.start_frame = max(0, int(start_frame))
        self.max_frames = max_frames
        self.reconnect_attempts = max(0, int(reconnect_attempts))

        self.source_arg = self._normalise(path)
        self.is_live = not isinstance(self.source_arg, str) or str(
            self.source_arg
        ).startswith(STREAM_PREFIXES)

        self.capture = cv2.VideoCapture(self.source_arg)
        if not self.capture.isOpened():
            raise FileNotFoundError(f"could not open video source {path!r}")

        if buffer_size is None:
            buffer_size = 1 if self.is_live else None
        if buffer_size is not None:
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, int(buffer_size))

        self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fps = float(self.capture.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = fps if 0.0 < fps < 1000.0 else 30.0

        total = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.frame_count = max(0, total) if not self.is_live else 0

        if self.start_frame and not self.is_live:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)

    @staticmethod
    def _normalise(path):
        """Turn ``"0"`` into camera index ``0`` while leaving paths and URLs alone."""
        if isinstance(path, int):
            return path
        text = str(path)
        if text.isdigit():
            return int(text)
        return text

    def __iter__(self) -> Iterator[Tuple[int, float, np.ndarray]]:
        raw_index = self.start_frame
        yielded = 0
        failures = 0
        started = time.monotonic()

        while True:
            ok, frame = self.capture.read()
            if not ok:
                if self.is_live and failures < self.reconnect_attempts:
                    failures += 1
                    time.sleep(0.5)
                    self._reopen()
                    continue
                break
            failures = 0

            if (raw_index - self.start_frame) % self.stride == 0:
                timestamp = (
                    time.monotonic() - started if self.is_live else raw_index / self.fps
                )
                yield raw_index, timestamp, frame
                yielded += 1
                if self.max_frames is not None and yielded >= self.max_frames:
                    break
            raw_index += 1

    def _reopen(self) -> None:
        self.capture.release()
        self.capture = self._cv2.VideoCapture(self.source_arg)

    def close(self) -> None:
        if getattr(self, "capture", None) is not None:
            self.capture.release()

    @property
    def effective_fps(self) -> float:
        """Frame rate *after* striding -- what the tracker should be told."""
        return self.fps / self.stride


class ImageFolderSource(FrameSource):
    """Treats a directory of images as a video, ordered by filename.

    Args:
        folder: directory to read.
        fps: synthetic frame rate used to derive timestamps.
        pattern: glob to select files; defaults to every known image suffix.
        max_frames: stop after this many images.
    """

    def __init__(
        self,
        folder,
        fps: float = 30.0,
        pattern: Optional[str] = None,
        max_frames: Optional[int] = None,
    ) -> None:
        import cv2

        self._cv2 = cv2
        self.folder = Path(folder)
        if not self.folder.is_dir():
            raise NotADirectoryError(f"{folder!r} is not a directory")

        if pattern:
            files: List[Path] = sorted(self.folder.glob(pattern))
        else:
            files = sorted(
                p for p in self.folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
            )
        if not files:
            raise FileNotFoundError(f"no images found in {folder!r}")

        self.files = files[:max_frames] if max_frames else files
        self.fps = float(fps)
        self.frame_count = len(self.files)

        first = cv2.imread(str(self.files[0]))
        if first is None:
            raise OSError(f"could not read {self.files[0]}")
        self.height, self.width = first.shape[:2]

    def __iter__(self) -> Iterator[Tuple[int, float, np.ndarray]]:
        for index, path in enumerate(self.files):
            frame = self._cv2.imread(str(path))
            if frame is None:
                continue
            yield index, index / self.fps, frame


class SyntheticSource(FrameSource):
    """Renders a :class:`~visionflow.utils.scene.SyntheticScene`.

    Lets the whole pipeline run with no video file and no model weights, which
    is what ``visionflow demo`` uses.
    """

    def __init__(
        self,
        scene=None,
        fps: float = 30.0,
        max_frames: Optional[int] = None,
    ) -> None:
        from ..utils.scene import SyntheticScene

        self.scene = scene or SyntheticScene()
        self.width = self.scene.width
        self.height = self.scene.height
        self.fps = float(fps)
        self.frame_count = max_frames or self.scene.num_frames
        self.max_frames = self.frame_count

    def __iter__(self) -> Iterator[Tuple[int, float, np.ndarray]]:
        index = 0
        while self.max_frames == 0 or index < self.max_frames:
            yield index, index / self.fps, self.scene.render(index)
            index += 1


def create_source(spec, **kwargs) -> FrameSource:
    """Build the right source for a user-supplied string.

    ``"demo"`` gives the synthetic scene, ``"0"`` (or any integer) a webcam,
    an ``rtsp://`` URL a stream, a directory an image sequence, and anything
    else is opened as a video file.
    """
    if isinstance(spec, FrameSource):
        return spec

    if isinstance(spec, str):
        if spec.lower() in {"demo", "synthetic"}:
            allowed = {"fps", "max_frames", "scene"}
            return SyntheticSource(**{k: v for k, v in kwargs.items() if k in allowed})
        if not spec.isdigit() and not spec.startswith(STREAM_PREFIXES):
            path = Path(spec)
            if path.is_dir():
                allowed = {"fps", "pattern", "max_frames"}
                return ImageFolderSource(
                    path, **{k: v for k, v in kwargs.items() if k in allowed}
                )
            if not path.exists():
                raise FileNotFoundError(f"no such video source: {spec}")

    allowed = {
        "stride",
        "start_frame",
        "max_frames",
        "reconnect_attempts",
        "buffer_size",
    }
    return VideoSource(spec, **{k: v for k, v in kwargs.items() if k in allowed})
