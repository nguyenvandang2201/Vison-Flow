"""A scripted synthetic scene, so the pipeline runs with no weights and no video.

Everything in the scene is analytic: given a frame index you can ask for the
exact ground-truth boxes, or render a frame that draws them. That makes it a
demo source, a benchmark harness, and a tracker test fixture at once -- and
because ground truth is known, tracking accuracy can actually be measured.

Actors bounce around the frame at constant velocity and periodically vanish for
a few frames, which is what forces the tracker's occlusion handling to work.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

__all__ = ["Actor", "SyntheticScene"]

# A small, readable label space -- indices deliberately match COCO so the
# synthetic scene and a real YOLO model can share the same config.
SCENE_CLASSES = {0: "person", 2: "car", 5: "bus", 7: "truck"}


@dataclass
class Actor:
    """One object moving through the scene."""

    class_id: int
    position: np.ndarray  # (2,) centre in pixels
    velocity: np.ndarray  # (2,) pixels per frame
    size: np.ndarray  # (2,) width, height
    born: int
    lifetime: int
    blink_start: int = -1
    blink_length: int = 0

    def visible_at(self, frame_index: int) -> bool:
        if not (self.born <= frame_index < self.born + self.lifetime):
            return False
        blinking = self.blink_length > 0 and (
            self.blink_start <= frame_index < self.blink_start + self.blink_length
        )
        return not blinking


class SyntheticScene:
    """Deterministic moving-object scene with known ground truth.

    Args:
        width: frame width in pixels.
        height: frame height in pixels.
        num_actors: how many objects live in the scene at once.
        num_frames: length of the scene; ``0`` means it never ends.
        seed: RNG seed -- the same seed always yields the same scene.
    """

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        num_actors: int = 8,
        num_frames: int = 300,
        seed: int = 7,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.num_frames = int(num_frames)
        self.seed = int(seed)
        self._rng = np.random.default_rng(seed)
        self.actors: List[Actor] = [self._spawn(i) for i in range(int(num_actors))]

    def _spawn(self, index: int) -> Actor:
        rng = self._rng
        class_id = int(rng.choice(list(SCENE_CLASSES)))
        w = float(rng.uniform(48, 96) * (1.6 if class_id != 0 else 1.0))
        h = float(rng.uniform(96, 150) if class_id == 0 else rng.uniform(56, 90))

        position = np.array(
            [rng.uniform(w, self.width - w), rng.uniform(h, self.height - h)],
            dtype=np.float64,
        )
        speed = rng.uniform(2.5, 7.0)
        angle = rng.uniform(0, 2 * np.pi)
        velocity = np.array([np.cos(angle), np.sin(angle)], dtype=np.float64) * speed

        born = int(index * 3)
        lifetime = 10**9 if self.num_frames == 0 else self.num_frames * 2
        # Every other actor disappears for a stretch, simulating an occlusion.
        blink_start = int(rng.integers(40, 160)) if index % 2 == 0 else -1
        blink_length = int(rng.integers(4, 12)) if blink_start > 0 else 0

        return Actor(
            class_id=class_id,
            position=position,
            velocity=velocity,
            size=np.array([w, h], dtype=np.float64),
            born=born,
            lifetime=lifetime,
            blink_start=blink_start,
            blink_length=blink_length,
        )

    # ---------------------------------------------------------------- geometry
    def _position_at(self, actor: Actor, frame_index: int) -> np.ndarray:
        """Closed-form position with reflection off the frame borders."""
        elapsed = max(0, frame_index - actor.born)
        raw = actor.position + actor.velocity * elapsed
        half = actor.size / 2.0

        out = np.empty(2, dtype=np.float64)
        for axis, span in enumerate((self.width, self.height)):
            lo, hi = half[axis], span - half[axis]
            if hi <= lo:
                out[axis] = span / 2.0
                continue
            # Fold the unbounded coordinate into [lo, hi] with a triangle wave.
            period = 2.0 * (hi - lo)
            offset = (raw[axis] - lo) % period
            out[axis] = lo + (offset if offset <= hi - lo else period - offset)
        return out

    def boxes_at(self, frame_index: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ground truth for a frame.

        Returns:
            ``(xyxy, class_ids, actor_ids)`` where ``actor_ids`` are stable
            identities usable as tracking ground truth.
        """
        boxes, classes, ids = [], [], []
        for actor_id, actor in enumerate(self.actors):
            if not actor.visible_at(frame_index):
                continue
            cx, cy = self._position_at(actor, frame_index)
            w, h = actor.size
            boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
            classes.append(actor.class_id)
            ids.append(actor_id)

        if not boxes:
            return (
                np.empty((0, 4), np.float32),
                np.empty(0, np.int32),
                np.empty(0, np.int32),
            )
        return (
            np.asarray(boxes, dtype=np.float32),
            np.asarray(classes, dtype=np.int32),
            np.asarray(ids, dtype=np.int32),
        )

    # ----------------------------------------------------------------- render
    def render(self, frame_index: int) -> np.ndarray:
        """Draw the frame: a gradient backdrop with a filled box per actor."""
        import cv2

        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        ramp = np.linspace(38, 18, self.height, dtype=np.uint8)[:, None]
        frame[:, :, 0] = ramp + 14
        frame[:, :, 1] = ramp + 6
        frame[:, :, 2] = ramp

        # Faint grid, so motion is visible even in a still screenshot.
        for x in range(0, self.width, 80):
            cv2.line(frame, (x, 0), (x, self.height), (30, 34, 40), 1)
        for y in range(0, self.height, 80):
            cv2.line(frame, (0, y), (self.width, y), (30, 34, 40), 1)

        boxes, classes, actor_ids = self.boxes_at(frame_index)
        for box, class_id, actor_id in zip(boxes, classes, actor_ids):
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            hue = int((actor_id * 47) % 180)
            color = cv2.cvtColor(
                np.uint8([[[hue, 190, 235]]]), cv2.COLOR_HSV2BGR
            )[0][0].tolist()
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (245, 245, 245), 2)
            cv2.putText(
                frame,
                SCENE_CLASSES.get(int(class_id), "?"),
                (x1 + 6, y1 + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (20, 20, 20),
                1,
                cv2.LINE_AA,
            )
        return frame

    def __len__(self) -> int:
        return self.num_frames

    def clone(self) -> "SyntheticScene":
        """A second scene with identical actors -- source and detector share one."""
        return SyntheticScene(
            width=self.width,
            height=self.height,
            num_actors=len(self.actors),
            num_frames=self.num_frames,
            seed=self.seed,
        )
