"""Interactive editor for drawing counting lines and monitored zones.

Typing polygon coordinates by hand is miserable and error-prone. This opens one
frame from the source, lets you click the shapes onto it, and writes them
straight into a config file the pipeline can run.

Keys
    z / l   switch to polygon (zone) or line mode
    click   add a point
    enter   finish the current shape
    u       undo the last point
    d       delete the last finished shape
    r       rename the last finished shape
    s       save and quit
    q / esc quit without saving
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .logging import get_logger

__all__ = ["run_editor"]

log = get_logger("zones")

ZONE_COLOR = (255, 200, 0)
LINE_COLOR = (80, 220, 255)
PENDING_COLOR = (200, 200, 200)


def _load_frame(source: str, frame_index: int):
    """Grab a single frame from a video, image or image folder."""
    import cv2

    path = Path(source)
    if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        frame = cv2.imread(str(path))
        if frame is None:
            raise FileNotFoundError(f"could not read image {source}")
        return frame

    from ..io.source import create_source

    with create_source(source, max_frames=frame_index + 1) as reader:
        frame = None
        for index, _, candidate in reader:
            frame = candidate
            if index >= frame_index:
                break
    if frame is None:
        raise FileNotFoundError(f"could not read a frame from {source}")
    return frame


class _EditorState:
    """The shapes drawn so far, plus the one being drawn."""

    def __init__(self) -> None:
        self.mode = "zone"  # zone | line
        self.pending: List[Tuple[int, int]] = []
        self.zones: List[Dict[str, Any]] = []
        self.lines: List[Dict[str, Any]] = []

    def add_point(self, x: int, y: int) -> None:
        self.pending.append((int(x), int(y)))
        if self.mode == "line" and len(self.pending) == 2:
            self.finish()

    def undo(self) -> None:
        if self.pending:
            self.pending.pop()

    def finish(self) -> Optional[str]:
        """Commit the pending shape. Returns a message for the status bar."""
        if self.mode == "line":
            if len(self.pending) < 2:
                return "a line needs 2 points"
            name = f"line_{len(self.lines) + 1}"
            self.lines.append(
                {
                    "name": name,
                    "start": list(self.pending[0]),
                    "end": list(self.pending[1]),
                }
            )
            self.pending = []
            return f"added {name}"

        if len(self.pending) < 3:
            return "a zone needs at least 3 points"
        name = f"zone_{len(self.zones) + 1}"
        self.zones.append(
            {
                "name": name,
                "polygon": [list(point) for point in self.pending],
                "anchor": "bottom_center",
            }
        )
        self.pending = []
        return f"added {name}"

    def delete_last(self) -> Optional[str]:
        target = self.lines if self.mode == "line" else self.zones
        if not target:
            return "nothing to delete"
        removed = target.pop()
        return f"deleted {removed['name']}"

    @property
    def count(self) -> int:
        return len(self.zones) + len(self.lines)


def _draw(frame, state: _EditorState, status: str):
    import cv2

    canvas = frame.copy()

    for zone in state.zones:
        import numpy as np

        polygon = np.asarray(zone["polygon"], dtype=np.int32).reshape(-1, 1, 2)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [polygon], ZONE_COLOR)
        cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0, canvas)
        cv2.polylines(canvas, [polygon], True, ZONE_COLOR, 2, cv2.LINE_AA)
        cx = int(sum(p[0] for p in zone["polygon"]) / len(zone["polygon"]))
        cy = int(sum(p[1] for p in zone["polygon"]) / len(zone["polygon"]))
        cv2.putText(
            canvas, zone["name"], (cx - 30, cy), 0, 0.55, ZONE_COLOR, 2, cv2.LINE_AA
        )

    for line in state.lines:
        start, end = tuple(line["start"]), tuple(line["end"])
        cv2.line(canvas, start, end, LINE_COLOR, 2, cv2.LINE_AA)
        cv2.circle(canvas, start, 5, LINE_COLOR, -1)
        cv2.circle(canvas, end, 5, LINE_COLOR, -1)
        mid = ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2)
        cv2.putText(
            canvas, line["name"], (mid[0] - 25, mid[1] - 10), 0, 0.55, LINE_COLOR, 2, cv2.LINE_AA
        )

    for i, point in enumerate(state.pending):
        cv2.circle(canvas, point, 5, PENDING_COLOR, -1)
        if i > 0:
            cv2.line(canvas, state.pending[i - 1], point, PENDING_COLOR, 2, cv2.LINE_AA)

    bar_height = 34
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], bar_height), (24, 24, 24), -1)
    hint = (
        f"[{state.mode}]  click: add point   enter: finish   u: undo   "
        f"d: delete   z/l: mode   s: save   q: quit   |  {status}"
    )
    cv2.putText(canvas, hint, (10, 22), 0, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
    return canvas


def _write_config(
    output: Path, state: _EditorState, source: str, existing: Optional[str]
) -> None:
    from ..config import Config

    config = Config.load(existing) if existing else Config()
    data = config.to_dict()
    data["source"]["path"] = source
    data["analytics"]["zones"] = list(data["analytics"].get("zones") or []) + state.zones
    data["analytics"]["lines"] = list(data["analytics"].get("lines") or []) + state.lines

    Config.from_dict(data).save(output)


def run_editor(
    source: str,
    output: str,
    frame_index: int = 0,
    existing: Optional[str] = None,
) -> int:
    """Open the editor. Returns a process exit code."""
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise ImportError("the zone editor needs OpenCV: pip install opencv-python") from exc

    frame = _load_frame(source, frame_index)
    state = _EditorState()
    status = "draw a shape to begin"
    window = "VisionFlow - zone editor"

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, min(1400, frame.shape[1]), min(900, frame.shape[0] + 34))

    def on_mouse(event, x, y, flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state.add_point(x, y)

    cv2.setMouseCallback(window, on_mouse)

    try:
        while True:
            cv2.imshow(window, _draw(frame, state, status))
            key = cv2.waitKey(20) & 0xFF

            if key in (ord("q"), 27):
                log.info("cancelled -- nothing written")
                return 1
            if key in (13, 10):  # enter
                status = state.finish() or status
            elif key == ord("u"):
                state.undo()
                status = "undid last point"
            elif key == ord("d"):
                status = state.delete_last() or status
            elif key == ord("z"):
                state.mode, state.pending = "zone", []
                status = "polygon mode"
            elif key == ord("l"):
                state.mode, state.pending = "line", []
                status = "line mode"
            elif key == ord("s"):
                if state.count == 0:
                    status = "draw at least one shape before saving"
                    continue
                _write_config(Path(output), state, source, existing)
                log.info(
                    "wrote %s (%d zones, %d lines)",
                    output,
                    len(state.zones),
                    len(state.lines),
                )
                return 0
    finally:
        cv2.destroyWindow(window)
