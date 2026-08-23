"""ByteTrack: multi-object tracking that keeps the low-confidence detections.

The idea behind ByteTrack (Zhang et al., ECCV 2022) is that boxes a detector
scores poorly are usually not noise -- they are occluded or motion-blurred
versions of objects already being tracked. Throwing them away is what causes id
switches. So association runs twice per frame:

1. High-confidence detections are matched against every live track.
2. Whatever tracks are still unmatched get a second chance against the
   *low*-confidence detections, which recovers objects mid-occlusion.

Only leftovers from the first pass are ever allowed to spawn new tracks, so the
low-score boxes rescue existing identities without polluting the track set.
"""

from __future__ import annotations

from enum import IntEnum
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..core.geometry import xyah_to_xyxy, xyxy_to_xyah
from ..core.types import Detections
from .base import BaseTracker
from .kalman import KalmanFilter
from .matching import class_gate, fuse_score, gate_cost_matrix, iou_distance, linear_assignment

__all__ = ["ByteTrack", "STrack", "TrackState"]


class TrackState(IntEnum):
    NEW = 0
    TRACKED = 1
    LOST = 2
    REMOVED = 3


class STrack:
    """One tracked object: a Kalman state plus its lifecycle bookkeeping."""

    __slots__ = (
        "track_id",
        "state",
        "confirmed",
        "mean",
        "covariance",
        "score",
        "class_id",
        "frame_id",
        "start_frame",
        "tracklet_len",
        "times_activated",
        "det_index",
        "_box",
    )

    def __init__(self, xyxy: np.ndarray, score: float, class_id: int) -> None:
        self._box = np.asarray(xyxy, dtype=np.float32).reshape(4)
        self.score = float(score)
        self.class_id = int(class_id)

        self.track_id = -1
        self.state = TrackState.NEW
        self.confirmed = False
        self.mean: Optional[np.ndarray] = None
        self.covariance: Optional[np.ndarray] = None

        self.frame_id = 0
        self.start_frame = 0
        self.tracklet_len = 0
        self.times_activated = 0
        self.det_index = -1

    # ------------------------------------------------------------- properties
    @property
    def xyxy(self) -> np.ndarray:
        """Current box estimate, from the filter once the track is initialised."""
        if self.mean is None:
            return self._box.copy()
        return xyah_to_xyxy(self.mean[:4].reshape(1, 4))[0]

    @property
    def xyah(self) -> np.ndarray:
        return xyxy_to_xyah(self._box.reshape(1, 4))[0]

    @property
    def is_activated(self) -> bool:
        """True once the track has survived past its probationary first frame."""
        return self.confirmed

    @property
    def age(self) -> int:
        return self.frame_id - self.start_frame + 1

    # -------------------------------------------------------------- lifecycle
    def predict(self, kalman_filter: KalmanFilter) -> None:
        if self.mean is None:
            return
        mean = self.mean.copy()
        if self.state != TrackState.TRACKED:
            mean[7] = 0.0  # a lost track should not keep growing/shrinking
        self.mean, self.covariance = kalman_filter.predict(mean, self.covariance)

    def activate(self, kalman_filter: KalmanFilter, frame_id: int, track_id: int) -> None:
        """Start a brand new track from this detection."""
        self.track_id = track_id
        self.mean, self.covariance = kalman_filter.initiate(self.xyah)
        self.tracklet_len = 0
        self.state = TrackState.TRACKED
        self.times_activated = 1
        # On the very first frame there is no earlier evidence to wait for, so
        # tracks are trusted immediately; later ones stay on probation until
        # they are matched again next frame.
        self.confirmed = frame_id == 1
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(
        self,
        detection: "STrack",
        kalman_filter: KalmanFilter,
        frame_id: int,
        new_id: Optional[int] = None,
    ) -> None:
        """Revive a lost track from a fresh detection, keeping its id by default."""
        self.mean, self.covariance = kalman_filter.update(
            self.mean, self.covariance, detection.xyah
        )
        self._box = detection._box.copy()
        self.tracklet_len = 0
        self.state = TrackState.TRACKED
        self.times_activated += 1
        self.confirmed = True
        self.frame_id = frame_id
        self.score = detection.score
        self.class_id = detection.class_id
        self.det_index = detection.det_index
        if new_id is not None:
            self.track_id = new_id

    def update(self, detection: "STrack", kalman_filter: KalmanFilter, frame_id: int) -> None:
        """Correct the filter with an associated detection."""
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.times_activated += 1
        self.mean, self.covariance = kalman_filter.update(
            self.mean, self.covariance, detection.xyah
        )
        self._box = detection._box.copy()
        self.state = TrackState.TRACKED
        self.confirmed = True
        self.score = detection.score
        self.class_id = detection.class_id
        self.det_index = detection.det_index

    def mark_lost(self) -> None:
        self.state = TrackState.LOST

    def mark_removed(self) -> None:
        self.state = TrackState.REMOVED

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return (
            f"STrack(id={self.track_id}, state={self.state.name}, "
            f"frames={self.start_frame}-{self.frame_id})"
        )


# ------------------------------------------------------------------- helpers
def _join(a: List[STrack], b: List[STrack]) -> List[STrack]:
    """Union of two track lists, keeping the first occurrence of each id."""
    seen = {t.track_id for t in a}
    return a + [t for t in b if t.track_id not in seen]


def _subtract(a: List[STrack], b: List[STrack]) -> List[STrack]:
    """Every track in ``a`` whose id does not appear in ``b``."""
    drop = {t.track_id for t in b}
    return [t for t in a if t.track_id not in drop]


def _remove_duplicates(
    a: List[STrack], b: List[STrack], iou_threshold: float = 0.15
) -> Tuple[List[STrack], List[STrack]]:
    """Drop near-identical tracks that appear in both lists, keeping the older one."""
    if not a or not b:
        return a, b
    dist = iou_distance(
        np.stack([t.xyxy for t in a]), np.stack([t.xyxy for t in b])
    )
    pairs = np.nonzero(dist < iou_threshold)
    drop_a, drop_b = set(), set()
    for i, j in zip(*pairs):
        if a[i].age > b[j].age:
            drop_b.add(int(j))
        else:
            drop_a.add(int(i))
    return (
        [t for i, t in enumerate(a) if i not in drop_a],
        [t for j, t in enumerate(b) if j not in drop_b],
    )


class ByteTrack(BaseTracker):
    """ByteTrack multi-object tracker.

    Args:
        track_activation_threshold: detections at or above this score take part
            in the first association pass and may start new tracks.
        low_detection_threshold: floor for the second association pass. Boxes
            below this are discarded entirely.
        minimum_matching_threshold: maximum ``1 - IoU`` cost accepted as a match
            in the first pass. Higher values associate more aggressively.
        lost_track_buffer: how many frames (at ``frame_rate``) a track survives
            without a detection before it is deleted for good.
        frame_rate: source frame rate, used to scale ``lost_track_buffer`` so the
            buffer means the same amount of *time* on 15 and 60 FPS sources.
        minimum_consecutive_frames: a new track is not reported until it has
            been matched this many times, which suppresses one-frame flickers.
        per_class: when True, a track can only ever match a detection of the
            same class. Off by default, matching the reference implementation.
    """

    def __init__(
        self,
        track_activation_threshold: float = 0.25,
        low_detection_threshold: float = 0.1,
        minimum_matching_threshold: float = 0.8,
        lost_track_buffer: int = 30,
        frame_rate: float = 30.0,
        minimum_consecutive_frames: int = 1,
        per_class: bool = False,
    ) -> None:
        if not 0.0 <= low_detection_threshold <= track_activation_threshold <= 1.0:
            raise ValueError(
                "expected 0 <= low_detection_threshold <= track_activation_threshold <= 1, "
                f"got {low_detection_threshold} and {track_activation_threshold}"
            )
        self.track_activation_threshold = float(track_activation_threshold)
        self.low_detection_threshold = float(low_detection_threshold)
        self.minimum_matching_threshold = float(minimum_matching_threshold)
        self.lost_track_buffer = int(lost_track_buffer)
        self.frame_rate = float(frame_rate)
        self.minimum_consecutive_frames = max(1, int(minimum_consecutive_frames))
        self.per_class = bool(per_class)

        # Express the buffer in frames of the actual source, not of a 30 FPS one.
        self.max_time_lost = max(1, int(self.frame_rate / 30.0 * self.lost_track_buffer))

        self.kalman_filter = KalmanFilter()
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.frame_id = 0
        self._next_track_id = 1
        self.tracked_tracks: List[STrack] = []
        self.lost_tracks: List[STrack] = []
        self.removed_tracks: List[STrack] = []

    def _allocate_id(self) -> int:
        track_id = self._next_track_id
        self._next_track_id += 1
        return track_id

    @property
    def active_tracks(self) -> List[STrack]:
        """Tracks currently being followed, in id order."""
        return sorted(
            (t for t in self.tracked_tracks if t.is_activated), key=lambda t: t.track_id
        )

    # ----------------------------------------------------------------- update
    def update(self, detections: Detections) -> Detections:
        """Advance one frame and return the detections that belong to a track."""
        self.frame_id += 1

        det_high, det_low = self._split_detections(detections)
        activated, refound = [], []

        # Tracks that were matched last frame, plus everything currently lost.
        unconfirmed = [t for t in self.tracked_tracks if not t.is_activated]
        confirmed = [t for t in self.tracked_tracks if t.is_activated]
        pool = _join(confirmed, self.lost_tracks)

        for track in pool:
            track.predict(self.kalman_filter)

        # -- pass 1: confident detections against every live track -----------
        matches, unmatched_tracks, unmatched_dets = self._associate(
            pool, det_high, self.minimum_matching_threshold, use_score=True
        )
        for track_idx, det_idx in matches:
            track, det = pool[track_idx], det_high[det_idx]
            if track.state == TrackState.TRACKED:
                track.update(det, self.kalman_filter, self.frame_id)
                activated.append(track)
            else:
                track.re_activate(det, self.kalman_filter, self.frame_id)
                refound.append(track)

        # -- pass 2: the leftovers against the weak detections ---------------
        remaining = [pool[i] for i in unmatched_tracks if pool[i].state == TrackState.TRACKED]
        matches, unmatched_remaining, _ = self._associate(
            remaining, det_low, threshold=0.5, use_score=False
        )
        for track_idx, det_idx in matches:
            track = remaining[track_idx]
            track.update(det_low[det_idx], self.kalman_filter, self.frame_id)
            activated.append(track)

        newly_lost = []
        for idx in unmatched_remaining:
            track = remaining[idx]
            if track.state != TrackState.LOST:
                track.mark_lost()
                newly_lost.append(track)

        # -- unconfirmed tracks: one frame old, must match or die ------------
        leftovers = [det_high[i] for i in unmatched_dets]
        matches, unmatched_unconfirmed, unmatched_leftovers = self._associate(
            unconfirmed, leftovers, threshold=0.7, use_score=True
        )
        for track_idx, det_idx in matches:
            unconfirmed[track_idx].update(leftovers[det_idx], self.kalman_filter, self.frame_id)
            activated.append(unconfirmed[track_idx])

        removed = []
        for idx in unmatched_unconfirmed:
            unconfirmed[idx].mark_removed()
            removed.append(unconfirmed[idx])

        # -- spawn tracks for whatever confident detections are still free ---
        for idx in unmatched_leftovers:
            det = leftovers[idx]
            if det.score < self.track_activation_threshold:
                continue
            det.activate(self.kalman_filter, self.frame_id, self._allocate_id())
            activated.append(det)

        # -- retire tracks that have been lost for too long ------------------
        for track in self.lost_tracks:
            if self.frame_id - track.frame_id > self.max_time_lost:
                track.mark_removed()
                removed.append(track)

        self._commit(activated, refound, newly_lost, removed)
        return self._as_detections(detections)

    # -------------------------------------------------------------- internals
    def _split_detections(self, detections: Detections) -> Tuple[List[STrack], List[STrack]]:
        """Bucket detections into the high- and low-confidence sets."""
        high: List[STrack] = []
        low: List[STrack] = []
        for i in range(len(detections)):
            score = float(detections.confidence[i])
            if score < self.low_detection_threshold:
                continue
            track = STrack(detections.xyxy[i], score, int(detections.class_id[i]))
            track.det_index = i
            (high if score >= self.track_activation_threshold else low).append(track)
        return high, low

    def _associate(
        self,
        tracks: Sequence[STrack],
        dets: Sequence[STrack],
        threshold: float,
        use_score: bool,
    ) -> Tuple[List[Tuple[int, int]], np.ndarray, np.ndarray]:
        """IoU association between a track pool and a detection pool."""
        if not tracks or not dets:
            return (
                [],
                np.arange(len(tracks), dtype=np.int64),
                np.arange(len(dets), dtype=np.int64),
            )

        track_boxes = np.stack([t.xyxy for t in tracks])
        det_boxes = np.stack([d.xyxy for d in dets])
        cost = iou_distance(track_boxes, det_boxes)

        if use_score:
            cost = fuse_score(cost, np.array([d.score for d in dets], dtype=np.float32))
        if self.per_class:
            cost = gate_cost_matrix(
                cost,
                class_gate([t.class_id for t in tracks], [d.class_id for d in dets]),
            )
        return linear_assignment(cost, threshold)

    def _commit(
        self,
        activated: List[STrack],
        refound: List[STrack],
        newly_lost: List[STrack],
        removed: List[STrack],
    ) -> None:
        """Fold this frame's outcome back into the tracker's track lists."""
        self.tracked_tracks = [t for t in self.tracked_tracks if t.state == TrackState.TRACKED]
        self.tracked_tracks = _join(self.tracked_tracks, activated)
        self.tracked_tracks = _join(self.tracked_tracks, refound)

        self.lost_tracks = _subtract(self.lost_tracks, self.tracked_tracks)
        self.lost_tracks.extend(newly_lost)
        self.lost_tracks = _subtract(self.lost_tracks, removed)

        self.removed_tracks = removed
        self.tracked_tracks, self.lost_tracks = _remove_duplicates(
            self.tracked_tracks, self.lost_tracks
        )

    def _as_detections(self, source: Detections) -> Detections:
        """Map this frame's confirmed tracks back onto the input detections."""
        indices, track_ids = [], []
        for track in self.tracked_tracks:
            if not track.is_activated or track.det_index < 0:
                continue
            if track.frame_id != self.frame_id:
                continue
            if track.times_activated < self.minimum_consecutive_frames:
                continue
            indices.append(track.det_index)
            track_ids.append(track.track_id)

        if not indices:
            return Detections.empty()

        order = np.argsort(indices)
        indices = np.asarray(indices, dtype=np.int64)[order]
        result = source[indices]
        result.tracker_id = np.asarray(track_ids, dtype=np.int32)[order]
        return result
